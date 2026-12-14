import Foundation

/// Compact 10-dimensional per-candidate feature vector used by `SessionCalibrationAdapter`
/// to adapt confirmation sensitivity/confidence to a studio photography batch without touching neural weights.
public struct CalibrationFeatureVector: Codable, Equatable, Sendable {
    public var values: [Float]

    public init(values: [Float]) {
        if values.count == 10 {
            self.values = values
        } else {
            var padded = Array(values.prefix(10))
            while padded.count < 10 { padded.append(0.0) }
            self.values = padded
        }
    }

    public init(
        aneCore: Float,
        aneProtMean: Float,
        area: Int,
        aspectRatio: Float,
        meanRawContrast: Float,
        meanChromaContrast: Float,
        meanTexture: Float,
        meanEdgeBand16: Float,
        defectType: DefectType
    ) {
        let logArea = min(max(logf(Float(max(1, area))) / logf(1200.0), 0.0), 1.5)
        let arNorm = min(max((aspectRatio - 1.0) / 8.0, 0.0), 1.5)
        self.values = [
            min(max(aneCore, 0.0), 1.0),
            min(max(aneProtMean, 0.0), 1.0),
            logArea,
            arNorm,
            min(max(meanRawContrast * 2.5, 0.0), 1.5),
            min(max(meanChromaContrast * 3.0, 0.0), 1.5),
            min(max(meanTexture, 0.0), 1.0),
            min(max(meanEdgeBand16, 0.0), 1.0),
            defectType == .hairOrLint ? 1.0 : 0.0,
            defectType == .brightDust ? 1.0 : 0.0
        ]
    }
}

/// Fitted linear calibration weights (`Codable` inside `RetouchSettings`) applied as a bounded
/// confidence delta `[-maxMagnitude, +maxMagnitude]` (`[-0.22, +0.22]`) across candidate triage & batches.
public struct SessionCalibrationWeights: Codable, Equatable, Sendable {
    public var weights: [Float]
    public var bias: Float
    public var positiveCount: Int
    public var negativeCount: Int
    public var maxMagnitude: Float

    public init(
        weights: [Float],
        bias: Float,
        positiveCount: Int,
        negativeCount: Int,
        maxMagnitude: Float = 0.22
    ) {
        if weights.count == 10 {
            self.weights = weights
        } else {
            var padded = Array(weights.prefix(10))
            while padded.count < 10 { padded.append(0.0) }
            self.weights = padded
        }
        self.bias = bias
        self.positiveCount = positiveCount
        self.negativeCount = negativeCount
        self.maxMagnitude = max(0.0, min(0.35, maxMagnitude))
    }

    public func confidenceDelta(for features: CalibrationFeatureVector) -> Float {
        guard features.values.count == 10, weights.count == 10 else { return 0.0 }
        var dot = bias
        for i in 0..<10 {
            dot += weights[i] * features.values[i]
        }
        // Smoothly squash via tanh and strictly bound inside [-maxMagnitude, +maxMagnitude]
        return tanhf(dot / 1.5) * maxMagnitude
    }
}

/// Pure-Swift L2-regularized logistic calibrator (`< 20 ms`, zero ML runtime dependencies).
public enum SessionCalibrationAdapter {
    /// Fits bounded confidence calibration weights from user-confirmed positive defects (manual additions
    /// / approved uncertain defects) and rejected false positives. Returns `nil` if fewer than 2 samples exist.
    public static func fit(
        positiveSamples: [CalibrationFeatureVector],
        negativeSamples: [CalibrationFeatureVector],
        lambda: Float = 0.35,
        iterations: Int = 80,
        maxMagnitude: Float = 0.22
    ) -> SessionCalibrationWeights? {
        let total = positiveSamples.count + negativeSamples.count
        guard total >= 2 else { return nil }

        var w = [Float](repeating: 0.0, count: 10)
        var b: Float = 0.0
        let invN = 1.0 / Float(total)
        let lr: Float = 0.45

        // Balance class contribution slightly if heavily skewed while preserving priors
        let posWeight: Float = positiveSamples.isEmpty ? 1.0 : min(3.0, max(0.35, Float(total) / Float(2 * positiveSamples.count)))
        let negWeight: Float = negativeSamples.isEmpty ? 1.0 : min(3.0, max(0.35, Float(total) / Float(2 * negativeSamples.count)))

        for _ in 0..<max(1, iterations) {
            var gradW = [Float](repeating: 0.0, count: 10)
            var gradB: Float = 0.0

            for sample in positiveSamples {
                var z = b
                for j in 0..<10 { z += w[j] * sample.values[j] }
                let p = 1.0 / (1.0 + expf(-max(-16.0, min(16.0, z))))
                let err = (p - 1.0) * posWeight
                gradB += err
                for j in 0..<10 {
                    gradW[j] += err * sample.values[j]
                }
            }

            for sample in negativeSamples {
                var z = b
                for j in 0..<10 { z += w[j] * sample.values[j] }
                let p = 1.0 / (1.0 + expf(-max(-16.0, min(16.0, z))))
                let err = p * negWeight
                gradB += err
                for j in 0..<10 {
                    gradW[j] += err * sample.values[j]
                }
            }

            b -= lr * (gradB * invN)
            for j in 0..<10 {
                let g = gradW[j] * invN + lambda * w[j]
                w[j] -= lr * g
            }
        }

        return SessionCalibrationWeights(
            weights: w,
            bias: b,
            positiveCount: positiveSamples.count,
            negativeCount: negativeSamples.count,
            maxMagnitude: maxMagnitude
        )
    }
}
