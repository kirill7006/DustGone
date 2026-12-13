// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "DustGone",
    defaultLocalization: "en",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(
            name: "DustGoneCore",
            targets: ["DustGoneCore"]
        ),
        .executable(
            name: "dustgone",
            targets: ["DustGoneCLI"]
        ),
        .executable(
            name: "DustGoneApp",
            targets: ["DustGoneApp"]
        ),
        .executable(
            name: "dustgone-testgen",
            targets: ["DustGoneTestGen"]
        )
    ],
    targets: [
        .target(
            name: "DustGoneCore",
            path: "Sources/DustGoneCore",
            exclude: ["Resources/.gitkeep"],
            resources: [
                .copy("Resources/DustClassifierANE.mlpackage")
            ],
            linkerSettings: [
                .linkedFramework("ImageIO"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("ColorSync"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Metal"),
                .linkedFramework("CoreML"),
                .linkedFramework("Vision"),
                .linkedFramework("UniformTypeIdentifiers")
            ]
        ),
        .executableTarget(
            name: "DustGoneCLI",
            dependencies: ["DustGoneCore"],
            path: "Sources/DustGoneCLI"
        ),
        .executableTarget(
            name: "DustGoneApp",
            dependencies: ["DustGoneCore"],
            path: "Sources/DustGoneApp",
            exclude: ["Resources/Info.plist"],
            resources: [
                .process("Resources/en.lproj"),
                .process("Resources/ru.lproj")
            ],
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("SwiftUI")
            ]
        ),
        .executableTarget(
            name: "DustGoneTestGen",
            dependencies: ["DustGoneCore"],
            path: "Sources/DustGoneTestGen",
            linkerSettings: [
                .linkedFramework("ImageIO"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("UniformTypeIdentifiers")
            ]
        ),
        .testTarget(
            name: "DustGoneTests",
            dependencies: ["DustGoneCore"],
            path: "Tests/DustGoneTests"
        )
    ]
)
