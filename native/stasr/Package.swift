// swift-tools-version: 6.0
// stasr: the Core ML / Apple Neural Engine speech recognizer used by `main.py --asr coreml`.
// Build with ./build.sh (output goes to .build/, which git ignores).
import PackageDescription

let package = Package(
    name: "stasr",
    platforms: [.macOS(.v14)],
    dependencies: [
        // Pinned: the Python side relies on this version's token timing behaviour.
        .package(url: "https://github.com/FluidInference/FluidAudio.git", exact: "0.18.3")
    ],
    targets: [
        .executableTarget(
            name: "stasr",
            dependencies: [.product(name: "FluidAudio", package: "FluidAudio")],
            path: "Sources/stasr",
            swiftSettings: [.swiftLanguageMode(.v5)]
        )
    ]
)
