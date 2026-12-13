import CoreML
import Foundation

public struct ANEDiagnosticsReport: Codable, Equatable, Sendable {
    public let modelPath: String
    public let computeUnitsRaw: Int
    public let modelStructureKind: String
    public let totalOps: Int
    public let anePreferredOps: Int
    public let gpuPreferredOps: Int
    public let cpuPreferredOps: Int
    public let aneSupportedOps: Int
    public let aneFraction: Float
    public let isANEActive: Bool

    public init(
        modelPath: String,
        computeUnitsRaw: Int,
        modelStructureKind: String,
        totalOps: Int,
        anePreferredOps: Int,
        gpuPreferredOps: Int,
        cpuPreferredOps: Int,
        aneSupportedOps: Int,
        aneFraction: Float,
        isANEActive: Bool
    ) {
        self.modelPath = modelPath
        self.computeUnitsRaw = computeUnitsRaw
        self.modelStructureKind = modelStructureKind
        self.totalOps = totalOps
        self.anePreferredOps = anePreferredOps
        self.gpuPreferredOps = gpuPreferredOps
        self.cpuPreferredOps = cpuPreferredOps
        self.aneSupportedOps = aneSupportedOps
        self.aneFraction = aneFraction
        self.isANEActive = isANEActive
    }

    public var summaryDescription: String {
        let pct = String(format: "%.1f%%", aneFraction * 100.0)
        return "ANE=\(isANEActive ? "active" : "inactive") (\(anePreferredOps)/\(totalOps) ops, \(pct), GPU=\(gpuPreferredOps), CPU=\(cpuPreferredOps), kind=\(modelStructureKind))"
    }
}

/// Runtime Core ML compute-plan inspector verifying Apple Neural Engine (ANE) dispatch
/// via macOS 15+ `MLComputePlan.load`.
public enum ANEDiagnostics: Sendable {

    public static func inspect(
        modelURL: URL,
        computeUnits: MLComputeUnits = .all
    ) async throws -> ANEDiagnosticsReport {
        try Task.checkCancellation()

        let config = MLModelConfiguration()
        config.computeUnits = computeUnits

        let plan = try await MLComputePlan.load(contentsOf: modelURL, configuration: config)

        var totalOps = 0
        var anePreferredOps = 0
        var gpuPreferredOps = 0
        var cpuPreferredOps = 0
        var aneSupportedOps = 0
        let structureKind: String

        func recordUsage(_ usage: MLComputePlan.DeviceUsage?) {
            guard let usage else { return }
            totalOps += 1
            switch usage.preferred {
            case .neuralEngine:
                anePreferredOps += 1
            case .gpu:
                gpuPreferredOps += 1
            case .cpu:
                cpuPreferredOps += 1
            @unknown default:
                break
            }
            if usage.supported.contains(where: {
                if case .neuralEngine = $0 { return true }
                return false
            }) {
                aneSupportedOps += 1
            }
        }

        func walkProgramBlock(_ block: MLModelStructure.Program.Block) {
            for op in block.operations {
                recordUsage(plan.deviceUsage(for: op))
                for nested in op.blocks {
                    walkProgramBlock(nested)
                }
            }
        }

        switch plan.modelStructure {
        case .program(let program):
            structureKind = "mlprogram"
            for (_, function) in program.functions {
                walkProgramBlock(function.block)
            }
        case .neuralNetwork(let nn):
            structureKind = "neuralnetwork"
            for layer in nn.layers {
                recordUsage(plan.deviceUsage(for: layer))
            }
        case .pipeline:
            structureKind = "pipeline"
        case .unsupported:
            structureKind = "unsupported"
        @unknown default:
            structureKind = "unknown"
        }

        let aneFraction: Float = totalOps > 0 ? Float(anePreferredOps) / Float(totalOps) : 0.0
        return ANEDiagnosticsReport(
            modelPath: modelURL.lastPathComponent,
            computeUnitsRaw: computeUnits.rawValue,
            modelStructureKind: structureKind,
            totalOps: totalOps,
            anePreferredOps: anePreferredOps,
            gpuPreferredOps: gpuPreferredOps,
            cpuPreferredOps: cpuPreferredOps,
            aneSupportedOps: aneSupportedOps,
            aneFraction: aneFraction,
            isANEActive: anePreferredOps > 0
        )
    }
}
