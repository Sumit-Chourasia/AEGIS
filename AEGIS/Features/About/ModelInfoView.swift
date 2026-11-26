//
//  ModelInfoView.swift
//  AEGIS
//
//  What the bundled model is, where its settings come from, and what it must not be used for.
//

import SwiftUI

struct ModelInfoView: View {
    @Environment(AppServices.self) private var services

    var body: some View {
        List {
            Section("Status") {
                switch services.modelStatus {
                case .loading:
                    ProgressView("Loading on-device model…")
                case .available:
                    StatusBadge(text: "On-device model loaded", systemImage: "checkmark.circle", tint: AEGISColor.verified)
                        .accessibilityIdentifier("modelStatusValue")
                case .unavailable(let reason):
                    Label(reason, systemImage: "xmark.octagon").foregroundStyle(.red)
                        .accessibilityIdentifier("modelStatusValue")
                }
            }
            if let config = services.modelConfiguration {
                Section("Model") {
                    LabeledContent("Version", value: config.modelVersion)
                        .accessibilityIdentifier("modelVersionValue")
                    LabeledContent("Architecture", value: config.architecture)
                    LabeledContent("Input", value: "\(config.inputWidth) × \(config.inputHeight) RGB")
                    LabeledContent("Classes", value: config.classes.joined(separator: ", "))
                    LabeledContent("Decision threshold", value: config.decisionThreshold.formatted(.number.precision(.fractionLength(2))))
                        .accessibilityIdentifier("decisionThresholdValue")
                    LabeledContent("Threshold policy", value: config.thresholdPolicy)
                    LabeledContent("Validation (n = \(config.validationSummary.n))",
                                   value: "recall \(config.validationSummary.recall.formatted(.percent.precision(.fractionLength(1)))), precision \(config.validationSummary.precision.formatted(.percent.precision(.fractionLength(1))))")
                }
                Section("Intended use") {
                    Text(config.intendedUse)
                    Text(config.scoreInterpretation).foregroundStyle(.secondary)
                }
                Section("Not intended for") {
                    ForEach(config.notIntendedFor, id: \.self) { Label($0, systemImage: "nosign") }
                }
                Section("Known limitations") {
                    ForEach(config.limitations, id: \.self) { Text($0).font(AEGISFont.metadata) }
                }
                Section("Provenance") {
                    LabeledContent("Core ML package SHA-256") { Text(config.coremlPackageSHA256.prefix(16) + "…").monospaced() }
                    LabeledContent("Selection record SHA-256") { Text(config.selectionSHA256.prefix(16) + "…").monospaced() }
                }
            }
            Section { AIAssistanceNotice() }
        }
        .navigationTitle("AI Model")
    }
}
