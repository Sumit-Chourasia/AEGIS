//
//  AppServices.swift
//  AEGIS
//
//  App-level dependency container, injected through the SwiftUI environment. Owns the
//  SwiftData container, the evidence file store and the on-device classifier.
//

import Foundation
import Observation
import SwiftData

enum ModelStatus: Equatable {
    case loading
    case available
    case unavailable(String)
}

@Observable
final class AppServices {
    let modelContainer: ModelContainer
    let fileStore: EvidenceFileStore
    /// Set if the persistent store could not be opened and the app fell back to memory.
    let persistenceWarning: String?
    private(set) var modelConfiguration: CrackModelConfiguration?
    private(set) var modelStatus: ModelStatus = .loading
    private(set) var classifier: (any CrackClassifier)?

    private let modelBundle: Bundle
    /// Behave like a build without the Core ML package (UI tests of the unavailable state).
    private let simulateMissingModelPackage: Bool

    init(modelContainer: ModelContainer, fileStore: EvidenceFileStore, persistenceWarning: String? = nil,
         modelBundle: Bundle = .main, simulateMissingModelPackage: Bool = false) {
        self.modelContainer = modelContainer
        self.fileStore = fileStore
        self.persistenceWarning = persistenceWarning
        self.modelBundle = modelBundle
        self.simulateMissingModelPackage = simulateMissingModelPackage
    }

    /// Launch argument used only by UI tests to run against an empty, isolated store.
    static let uiTestingIsolatedStoreArgument = "-AEGISUITestingIsolatedStore"
    /// Launch argument used only by UI tests: behave as if the Core ML package was not installed
    /// (the configuration is still read), to exercise the model-unavailable states.
    static let uiTestingMissingModelArgument = "-AEGISUITestingMissingModel"

    /// Production wiring: persistent store and Application Support evidence folder.
    static func live(arguments: [String] = ProcessInfo.processInfo.arguments) -> AppServices {
        if arguments.contains(uiTestingIsolatedStoreArgument), let memory = try? PersistenceController.makeContainer(inMemory: true) {
            let root = FileManager.default.temporaryDirectory.appendingPathComponent("AEGIS-UITest-\(UUID().uuidString)", isDirectory: true)
            return AppServices(modelContainer: memory, fileStore: EvidenceFileStore(rootURL: root),
                               simulateMissingModelPackage: arguments.contains(uiTestingMissingModelArgument))
        }
        let root = (try? EvidenceFileStore.defaultRootURL())
            ?? FileManager.default.temporaryDirectory.appendingPathComponent("AEGIS/Evidence", isDirectory: true)
        do {
            return AppServices(modelContainer: try PersistenceController.makeContainer(), fileStore: EvidenceFileStore(rootURL: root))
        } catch {
            // Never lose the ability to launch; make the problem visible instead.
            let memory = try? PersistenceController.makeContainer(inMemory: true)
            guard let memory else { fatalError("SwiftData could not create even an in-memory store: \(error)") }
            return AppServices(modelContainer: memory, fileStore: EvidenceFileStore(rootURL: root),
                               persistenceWarning: "Saved data could not be opened (\(error.localizedDescription)). "
                                   + "Changes in this session will not be kept.")
        }
    }

    /// Loads the bundled configuration and Core ML model. Failures leave a clear
    /// `unavailable` state; the app never substitutes a fake result.
    func loadModel() async {
        guard modelStatus == .loading || classifier == nil else { return }
        do {
            let configuration = try CrackModelConfiguration.load(from: modelBundle)
            modelConfiguration = configuration
            if simulateMissingModelPackage { throw CrackClassifierError.modelNotBundled(configuration.resourceName) }
            classifier = try await CoreMLCrackClassifier.load(configuration: configuration, bundle: modelBundle)
            modelStatus = .available
        } catch {
            classifier = nil
            modelStatus = .unavailable(error.localizedDescription)
        }
    }

    /// Used by tests and previews to inject a classifier explicitly.
    func useClassifier(_ classifier: any CrackClassifier) {
        self.classifier = classifier
        self.modelConfiguration = classifier.configuration
        self.modelStatus = .available
    }
}
