import Darwin
import Foundation
import os

public struct ResourceSnapshot: Codable, Sendable, Equatable {
    public let physFootprintBytes: UInt64
    public let physFootprintMB: Double
    public let thermalStateRaw: Int
    public let thermalStateLabel: String
    public let recommendedConcurrency: Int
    public let activeProcessorCount: Int
    public let physicalMemoryBytes: UInt64

    public init(
        physFootprintBytes: UInt64,
        thermalState: ProcessInfo.ThermalState,
        recommendedConcurrency: Int,
        activeProcessorCount: Int,
        physicalMemoryBytes: UInt64
    ) {
        self.physFootprintBytes = physFootprintBytes
        self.physFootprintMB = Double(physFootprintBytes) / (1024.0 * 1024.0)
        self.thermalStateRaw = thermalState.rawValue
        self.thermalStateLabel = ResourceGovernor.thermalLabel(for: thermalState)
        self.recommendedConcurrency = recommendedConcurrency
        self.activeProcessorCount = activeProcessorCount
        self.physicalMemoryBytes = physicalMemoryBytes
    }
}

/// Observes Mach `phys_footprint` memory usage and `ProcessInfo.thermalState` to adapt
/// batch concurrency and stay comfortably within unified memory and thermal budgets.
public final class ResourceGovernor: @unchecked Sendable {
    public static let shared = ResourceGovernor()

    /// Footprint soft threshold (2.5 GB) above which batch parallelism is throttled.
    public static let highFootprintThresholdBytes: UInt64 = 2_684_354_560 // 2.5 GiB
    /// Footprint critical threshold (3.5 GB) forcing single-worker processing.
    public static let criticalFootprintThresholdBytes: UInt64 = 3_758_096_384 // 3.5 GiB

    private let lock = OSAllocatedUnfairLock<State>(initialState: State())
    private nonisolated(unsafe) var observerToken: NSObjectProtocol?

    private struct State {
        var thermalState: ProcessInfo.ThermalState = ProcessInfo.processInfo.thermalState
        var observers: [UUID: @Sendable (ResourceSnapshot) -> Void] = [:]
    }

    public init() {
        let initialThermal = ProcessInfo.processInfo.thermalState
        lock.withLock { $0.thermalState = initialThermal }

        observerToken = NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            let nextThermal = ProcessInfo.processInfo.thermalState
            let handlers = self.lock.withLock { state -> [@Sendable (ResourceSnapshot) -> Void] in
                state.thermalState = nextThermal
                return Array(state.observers.values)
            }
            if !handlers.isEmpty {
                let snap = self.snapshot()
                for handler in handlers {
                    handler(snap)
                }
            }
        }
    }

    deinit {
        if let observerToken {
            NotificationCenter.default.removeObserver(observerToken)
        }
    }

    /// Reads the process physical memory footprint via Mach `task_vm_info.phys_footprint`.
    public static func currentFootprintBytes() -> UInt64 {
        var vmInfo = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result: kern_return_t = withUnsafeMutablePointer(to: &vmInfo) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        guard result == KERN_SUCCESS else {
            return 0
        }
        return vmInfo.phys_footprint
    }

    public func currentFootprintBytes() -> UInt64 {
        Self.currentFootprintBytes()
    }

    public var currentThermalState: ProcessInfo.ThermalState {
        let live = ProcessInfo.processInfo.thermalState
        lock.withLock { $0.thermalState = live }
        return live
    }

    /// Computes bounded batch concurrency based on core count, physical footprint, and thermal state.
    /// Reduces parallelism when `phys_footprint > 2.5 GB` or `thermalState` is `.serious`/`.critical`.
    public func recommendedBatchConcurrency(requestedMax: Int? = nil) -> Int {
        let cores = max(1, ProcessInfo.processInfo.activeProcessorCount)
        let defaultMax = min(4, max(2, cores / 2))
        let cap = max(1, requestedMax ?? defaultMax)

        let footprint = Self.currentFootprintBytes()
        let thermal = currentThermalState

        var allowed = cap
        if footprint >= Self.criticalFootprintThresholdBytes || thermal == .critical {
            allowed = 1
        } else if footprint > Self.highFootprintThresholdBytes || thermal == .serious {
            allowed = max(1, min(cap, 2) / 2)
            if footprint > Self.highFootprintThresholdBytes && thermal == .serious {
                allowed = 1
            } else {
                allowed = max(1, min(cap / 2, 2))
            }
        } else if thermal == .fair {
            allowed = max(1, min(cap, max(1, defaultMax - 1)))
        }

        return max(1, min(cap, allowed))
    }

    public func snapshot(requestedMaxConcurrency: Int? = nil) -> ResourceSnapshot {
        let footprint = Self.currentFootprintBytes()
        let thermal = currentThermalState
        let rec = recommendedBatchConcurrency(requestedMax: requestedMaxConcurrency)
        return ResourceSnapshot(
            physFootprintBytes: footprint,
            thermalState: thermal,
            recommendedConcurrency: rec,
            activeProcessorCount: ProcessInfo.processInfo.activeProcessorCount,
            physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory
        )
    }

    @discardableResult
    public func addObserver(_ handler: @escaping @Sendable (ResourceSnapshot) -> Void) -> UUID {
        let id = UUID()
        lock.withLock { $0.observers[id] = handler }
        return id
    }

    public func removeObserver(_ id: UUID) {
        _ = lock.withLock { $0.observers.removeValue(forKey: id) }
    }

    public static func thermalLabel(for state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }
}
