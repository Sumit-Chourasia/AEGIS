//
//  CoreMLCrackClassifier.swift
//  AEGIS
//
//  Production classifier: runs the bundled, selected Core ML model on-device. The model is
//  validated against its configuration at load time (input name/size, classes, model id),
//  so a swapped or mismatched model is reported as unavailable rather than used silently.
//

@preconcurrency import CoreML
import CoreGraphics
import Foundation

actor CoreMLCrackClassifier: CrackClassifier {
    nonisolated let configuration: CrackModelConfiguration
    private let model: MLModel

    private init(configuration: CrackModelConfiguration, model: MLModel) {
        self.configuration = configuration
        self.model = model
    }

    /// Loads `<resourceName>.mlmodelc` (Xcode compiles the bundled .mlpackage) from `bundle`.
    static func load(configuration: CrackModelConfiguration, bundle: Bundle) async throws -> CoreMLCrackClassifier {
        guard let url = bundle.url(forResource: configuration.resourceName, withExtension: "mlmodelc") else {
            throw CrackClassifierError.modelNotBundled(configuration.resourceName)
        }
        let mlConfig = MLModelConfiguration()
        mlConfig.computeUnits = .all
        let model = try await MLModel.load(contentsOf: url, configuration: mlConfig)
        try validate(model.modelDescription, against: configuration)
        return CoreMLCrackClassifier(configuration: configuration, model: model)
    }

    static func validate(_ description: MLModelDescription, against config: CrackModelConfiguration) throws {
        guard let input = description.inputDescriptionsByName[config.inputName],
              let constraint = input.imageConstraint else {
            throw CrackClassifierError.modelMismatch("image input '\(config.inputName)' not found")
        }
        guard constraint.pixelsWide == config.inputWidth, constraint.pixelsHigh == config.inputHeight else {
            throw CrackClassifierError.modelMismatch("input is \(constraint.pixelsWide)x\(constraint.pixelsHigh), "
                                                    + "configuration expects \(config.inputWidth)x\(config.inputHeight)")
        }
        guard description.outputDescriptionsByName[config.probabilitiesOutputName] != nil else {
            throw CrackClassifierError.modelMismatch("output '\(config.probabilitiesOutputName)' not found")
        }
        let metadata = description.metadata[MLModelMetadataKey.creatorDefinedKey] as? [String: String] ?? [:]
        guard metadata["aegis.model_id"] == config.modelID else {
            throw CrackClassifierError.modelMismatch("model id \(metadata["aegis.model_id"] ?? "missing") ≠ \(config.modelID)")
        }
        guard metadata["aegis.classes"] == config.classes.joined(separator: ",") else {
            throw CrackClassifierError.modelMismatch("class labels differ")
        }
        guard metadata["aegis.checkpoint_sha256"] == config.checkpointSHA256 else {
            throw CrackClassifierError.modelMismatch("checkpoint hash differs")
        }
    }

    func classify(region: CGImage) async throws -> CrackClassification {
        let input = try ImagePreprocessor.modelInput(from: region, width: configuration.inputWidth, height: configuration.inputHeight)
        return try classify(pixelBuffer: input)
    }

    /// Runs the model on an already prepared input buffer of the exact model size.
    func classify(pixelBuffer: CVPixelBuffer) throws -> CrackClassification {
        let provider = try MLDictionaryFeatureProvider(dictionary: [configuration.inputName: MLFeatureValue(pixelBuffer: pixelBuffer)])
        let output = try model.prediction(from: provider)
        guard let probabilities = output.featureValue(for: configuration.probabilitiesOutputName)?.dictionaryValue,
              let crack = probabilities[AnyHashable(configuration.positiveClass)]?.doubleValue else {
            throw CrackClassifierError.outputMissing(configuration.probabilitiesOutputName)
        }
        return CrackClassification.make(crackScore: crack, configuration: configuration)
    }
}
