// stasr: Parakeet TDT 0.6B v3 speech recognition on the Apple Neural Engine (Core ML, via FluidAudio).
//
//   stasr prepare [--models DIR]   download the models if missing, compile them for the Neural Engine
//                                  and run one warm-up pass (the one-time compile can take ~1-2 minutes)
//   stasr serve   [--models DIR]   offline only: load the models (never downloads) and answer requests
//
// Options: --precision int8-v2|int8 (encoder file, default int8-v2), --units ane|gpu|cpu|all (default ane),
//          --qos interactive|default (default interactive: recognition runs at user-interactive priority with a
//          latency-critical activity, so Apple Intelligence work on the Neural Engine doesn't hold it up for seconds).
//
// serve protocol (stdin/stdout, one request at a time):
//   on start  -> one JSON line {"ready": true, ...} or {"error": "..."} and exit code 1
//   request   <- uint32 little-endian sample count N, then N float32 little-endian samples (16 kHz mono);
//                N = 0 asks the helper to exit
//   response  -> one JSON line {"tokens": [[text, start_s, end_s], ...], "ms": compute_ms}
//                (times from the start of that window; a token starting a word begins with a space)
//                or {"error": "..."}
// Logs go to stderr.
import CoreML
import FluidAudio
import Foundation

setvbuf(stdout, nil, _IOFBF, 1 << 16)

enum StasrError: Error, CustomStringConvertible {
    case message(String)
    var description: String { if case .message(let s) = self { return s }; return "" }
}

func log(_ s: String) {
    FileHandle.standardError.write(("stasr: " + s + "\n").data(using: .utf8)!)
}

func reply(_ obj: [String: Any]) {
    let data = (try? JSONSerialization.data(withJSONObject: obj)) ?? Data("{\"error\":\"json\"}".utf8)
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data("\n".utf8))
}

let argv = Array(CommandLine.arguments.dropFirst())
func opt(_ name: String) -> String? {
    if let i = argv.firstIndex(of: name), i + 1 < argv.count { return argv[i + 1] }
    return nil
}
let command = argv.first ?? "help"
guard command == "serve" || command == "prepare" else {
    log("usage: stasr prepare|serve [--models DIR] [--precision int8-v2|int8] [--units ane|gpu|cpu|all]")
    exit(2)
}
let version = AsrModelVersion.v3
guard let precision = ParakeetEncoderPrecision(rawValue: opt("--precision") ?? "int8-v2") else {
    reply(["error": "unknown --precision"]); exit(2)
}
let unitsMap: [String: MLComputeUnits] = ["ane": .cpuAndNeuralEngine, "gpu": .cpuAndGPU, "cpu": .cpuOnly, "all": .all]
guard let units = unitsMap[opt("--units") ?? "ane"] else { reply(["error": "unknown --units"]); exit(2) }
let interactive = (opt("--qos") ?? "interactive") != "default"
var activity: NSObjectProtocol?
if interactive {
    // A command-line helper otherwise runs at default QoS; Neural Engine requests inherit the caller's priority,
    // and the system's own model work (notification summaries etc.) then gets in front of each update.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)
    activity = ProcessInfo.processInfo.beginActivity(
        options: [.userInitiated, .latencyCritical, .idleSystemSleepDisabled], reason: "live speech recognition")
}
let modelsDir = opt("--models").map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
    ?? AsrModels.defaultCacheDirectory(for: version)

func readExactly(_ n: Int) -> Data? {
    var out = Data()
    while out.count < n {
        let chunk = FileHandle.standardInput.readData(ofLength: n - out.count)
        if chunk.isEmpty { return nil }
        out.append(chunk)
    }
    return out
}

func run() async {
do {
    if command == "prepare" {
        log("models folder: \(modelsDir.path)")
        if !AsrModels.modelsExist(at: modelsDir, version: version, encoderPrecision: precision) {
            log("downloading Parakeet TDT 0.6B v3 (Core ML)...")
            _ = try await AsrModels.download(to: modelsDir, version: version, encoderPrecision: precision,
                                             encoderComputeUnits: units)
        }
    }
    let t0 = Date()
    let config = MLModelConfigurationUtils.defaultConfiguration(computeUnits: units)
    // serve never downloads: refuse to start if the models are not all there.
    guard AsrModels.modelsExist(at: modelsDir, version: version, encoderPrecision: precision) else {
        throw StasrError.message("Core ML models missing in \(modelsDir.path); run main.py --asr-prepare")
    }
    // load(from:) (not loadLocal) also loads the encoder's shorter-window functions; measured about
    // twice as fast per update as loadLocal on an M1 Max.
    let models = try await AsrModels.load(from: modelsDir, configuration: config, version: version,
                                          encoderPrecision: precision, encoderComputeUnits: units)
    let asr = AsrManager(config: ASRConfig(tdtConfig: TdtConfig(blankId: version.blankId),
                                           encoderHiddenSize: version.encoderHiddenSize))
    try await asr.loadModels(models)
    let layers = await asr.decoderLayerCount
    // Warm-up: the first prediction compiles the network for the Neural Engine (cached by macOS afterwards).
    var warm = TdtDecoderState.make(decoderLayers: layers)
    _ = try await asr.transcribe([Float](repeating: 0, count: 16000 * 2), decoderState: &warm)
    let loadS = Date().timeIntervalSince(t0)
    log(String(format: "ready in %.1fs (units %@, encoder %@)", loadS, opt("--units") ?? "ane", precision.rawValue))
    reply(["ready": true, "load_s": loadS, "models": modelsDir.path, "precision": precision.rawValue])
    fflush(stdout)
    if command == "prepare" { exit(0) }

    while true {
        guard let header = readExactly(4) else { break }
        let n = Int(header.withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }.littleEndian)
        if n == 0 { break }
        guard let body = readExactly(n * 4) else { break }
        let samples: [Float] = body.withUnsafeBytes { raw in
            (0..<n).map { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
        }
        do {
            var state = TdtDecoderState.make(decoderLayers: layers)
            let c0 = Date()
            let r = try await asr.transcribe(samples, decoderState: &state)
            let ms = Date().timeIntervalSince(c0) * 1000
            let toks: [[Any]] = (r.tokenTimings ?? []).map { t in
                [t.token.replacingOccurrences(of: "\u{2581}", with: " "), t.startTime, t.endTime]
            }
            reply(["tokens": toks, "ms": ms])
        } catch {
            reply(["error": "\(error)"])
        }
        fflush(stdout)
    }
} catch {
    log("failed: \(error)")
    reply(["error": "\(error)"])
    fflush(stdout)
    exit(1)
}
}
await Task(priority: interactive ? .high : .medium) { await run() }.value
