import Foundation

public struct EditCommand: Sendable, Equatable {
    public let id: UUID
    public let label: String
    public let timestamp: Date
    public let rect: PixelRect
    public let beforeRGB16: [UInt16]
    public let afterRGB16: [UInt16]
    public let beforeRGB8: [UInt8]?
    public let afterRGB8: [UInt8]?
    public let affectedDefectIDs: [UUID]

    public init(
        id: UUID = UUID(),
        label: String,
        timestamp: Date = Date(),
        rect: PixelRect,
        beforeRGB16: [UInt16],
        afterRGB16: [UInt16],
        beforeRGB8: [UInt8]? = nil,
        afterRGB8: [UInt8]? = nil,
        affectedDefectIDs: [UUID] = []
    ) {
        self.id = id
        self.label = label
        self.timestamp = timestamp
        self.rect = rect
        self.beforeRGB16 = beforeRGB16
        self.afterRGB16 = afterRGB16
        self.beforeRGB8 = beforeRGB8
        self.afterRGB8 = afterRGB8
        self.affectedDefectIDs = affectedDefectIDs
    }

    /// Captures an exact ROI-delta command from before and after snapshots of the ROI.
    public static func capture(
        label: String,
        rect: PixelRect,
        beforeRGB16: [UInt16],
        beforeRGB8: [UInt8]?,
        afterBuffer: ImageBuffer16,
        affectedDefectIDs: [UUID] = []
    ) -> EditCommand {
        let clamped = rect.clamped(toWidth: afterBuffer.width, height: afterBuffer.height)
        let after16 = afterBuffer.sliceRGB16(rect: clamped)
        let after8 = afterBuffer.sliceRGB8(rect: clamped)
        return EditCommand(
            label: label,
            rect: clamped,
            beforeRGB16: beforeRGB16,
            afterRGB16: after16,
            beforeRGB8: beforeRGB8,
            afterRGB8: after8,
            affectedDefectIDs: affectedDefectIDs
        )
    }

    public func applyUndo(to buffer: inout ImageBuffer16) {
        buffer.writeSlice(rect: rect, rgb16: beforeRGB16, rgb8: beforeRGB8)
    }

    public func applyRedo(to buffer: inout ImageBuffer16) {
        buffer.writeSlice(rect: rect, rgb16: afterRGB16, rgb8: afterRGB8)
    }
}

public struct EditHistory: Sendable {
    public let maxEntries: Int
    public private(set) var undoStack: [EditCommand] = []
    public private(set) var redoStack: [EditCommand] = []

    public init(maxEntries: Int = 100) {
        self.maxEntries = max(1, maxEntries)
    }

    public var canUndo: Bool { !undoStack.isEmpty }
    public var canRedo: Bool { !redoStack.isEmpty }
    public var undoCount: Int { undoStack.count }
    public var redoCount: Int { redoStack.count }

    public mutating func record(_ command: EditCommand) {
        redoStack.removeAll(keepingCapacity: false)
        undoStack.append(command)
        if undoStack.count > maxEntries {
            undoStack.removeFirst(undoStack.count - maxEntries)
        }
    }

    @discardableResult
    public mutating func undo(on buffer: inout ImageBuffer16) -> EditCommand? {
        guard let command = undoStack.popLast() else { return nil }
        command.applyUndo(to: &buffer)
        redoStack.append(command)
        return command
    }

    @discardableResult
    public mutating func redo(on buffer: inout ImageBuffer16) -> EditCommand? {
        guard let command = redoStack.popLast() else { return nil }
        command.applyRedo(to: &buffer)
        undoStack.append(command)
        return command
    }

    public mutating func clear() {
        undoStack.removeAll(keepingCapacity: false)
        redoStack.removeAll(keepingCapacity: false)
    }
}
