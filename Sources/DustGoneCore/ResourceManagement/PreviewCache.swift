import CoreGraphics
import Foundation
import os

public struct PreviewCacheKey: Hashable, Sendable {
    public let documentID: UUID
    public let revision: Int
    public let maxDimension: Int
    public let variant: String

    public init(documentID: UUID, revision: Int, maxDimension: Int, variant: String = "restored") {
        self.documentID = documentID
        self.revision = revision
        self.maxDimension = maxDimension
        self.variant = variant
    }
}

/// Memory-bounded LRU cache for downscaled `CGImage` previews (default ceiling: 128 MB).
public final class PreviewCache<Key: Hashable & Sendable>: @unchecked Sendable {
    public static var defaultMaxBytes: Int { 128 * 1024 * 1024 }

    public let maxBytes: Int

    private final class Node {
        let key: Key
        var image: CGImage
        var costBytes: Int
        var prev: Node?
        var next: Node?

        init(key: Key, image: CGImage, costBytes: Int) {
            self.key = key
            self.image = image
            self.costBytes = costBytes
        }
    }

    private struct Storage: @unchecked Sendable {
        var map: [Key: Node] = [:]
        var head: Node? // Most recently used
        var tail: Node? // Least recently used
        var totalBytes: Int = 0
    }

    private let lock = OSAllocatedUnfairLock<Storage>(initialState: Storage())

    public init(maxBytes: Int = PreviewCache.defaultMaxBytes) {
        self.maxBytes = max(1, maxBytes)
    }

    public var currentByteUsage: Int {
        lock.withLock { $0.totalBytes }
    }

    public var count: Int {
        lock.withLock { $0.map.count }
    }

    public func image(forKey key: Key) -> CGImage? {
        lock.withLock { storage in
            guard let node = storage.map[key] else { return nil }
            Self.moveToHead(node, in: &storage)
            return node.image
        }
    }

    public func insert(_ image: CGImage, forKey key: Key) {
        let cost = Self.estimatedByteSize(of: image)
        guard cost <= maxBytes else {
            // Single image exceeds budget; remove stale key if present without exceeding budget.
            remove(forKey: key)
            return
        }

        lock.withLock { storage in
            if let existing = storage.map[key] {
                storage.totalBytes -= existing.costBytes
                existing.image = image
                existing.costBytes = cost
                storage.totalBytes += cost
                Self.moveToHead(existing, in: &storage)
            } else {
                let node = Node(key: key, image: image, costBytes: cost)
                storage.map[key] = node
                Self.insertAtHead(node, in: &storage)
                storage.totalBytes += cost
            }

            while storage.totalBytes > maxBytes, let lru = storage.tail {
                Self.removeNode(lru, in: &storage)
                storage.map.removeValue(forKey: lru.key)
                storage.totalBytes -= lru.costBytes
            }
        }
    }

    public func remove(forKey key: Key) {
        lock.withLock { storage in
            guard let node = storage.map.removeValue(forKey: key) else { return }
            Self.removeNode(node, in: &storage)
            storage.totalBytes -= node.costBytes
        }
    }

    public func removeAll(where predicate: @Sendable (Key) -> Bool) {
        lock.withLock { storage in
            let matching = storage.map.keys.filter(predicate)
            for key in matching {
                if let node = storage.map.removeValue(forKey: key) {
                    Self.removeNode(node, in: &storage)
                    storage.totalBytes -= node.costBytes
                }
            }
        }
    }

    public func clear() {
        lock.withLock { storage in
            storage.map.removeAll(keepingCapacity: false)
            storage.head = nil
            storage.tail = nil
            storage.totalBytes = 0
        }
    }

    public static func estimatedByteSize(of image: CGImage) -> Int {
        max(1, image.bytesPerRow) * max(1, image.height)
    }

    private static func insertAtHead(_ node: Node, in storage: inout Storage) {
        node.prev = nil
        node.next = storage.head
        storage.head?.prev = node
        storage.head = node
        if storage.tail == nil {
            storage.tail = node
        }
    }

    private static func removeNode(_ node: Node, in storage: inout Storage) {
        let prev = node.prev
        let next = node.next
        if let prev {
            prev.next = next
        } else {
            storage.head = next
        }
        if let next {
            next.prev = prev
        } else {
            storage.tail = prev
        }
        node.prev = nil
        node.next = nil
    }

    private static func moveToHead(_ node: Node, in storage: inout Storage) {
        guard storage.head !== node else { return }
        removeNode(node, in: &storage)
        insertAtHead(node, in: &storage)
    }
}
