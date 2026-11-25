//
//  EvidenceDetailViews.swift
//  AEGIS
//

import SwiftData
import SwiftUI

struct EvidenceDetailView: View {
    let evidence: Evidence
    @State private var editingVerification = false

    private var editable: Bool { evidence.inspection?.status == .inProgress }

    var body: some View {
        List {
            Section("Selected region") {
                EvidenceThumbnail(evidence: evidence, fileName: evidence.regionFileName, size: 240)
                    .frame(maxWidth: .infinity)
                LabeledContent("Region", value: "\(evidence.regionSide) × \(evidence.regionSide) px at (\(evidence.regionX), \(evidence.regionY))")
                LabeledContent("Photo", value: "\(evidence.originalPixelWidth) × \(evidence.originalPixelHeight) px · \(evidence.source.displayName)")
                LabeledContent("Captured", value: evidence.capturedAt.formatted(date: .abbreviated, time: .shortened))
            }
            Section("Original photo") {
                EvidenceThumbnail(evidence: evidence, fileName: evidence.originalFileName, size: 240)
                    .frame(maxWidth: .infinity)
            }
            Section("AI result (unchanged model output)") {
                if let detection = evidence.primaryDetection {
                    ClassificationSummary(predictedLabel: detection.predictedLabel, crackScore: detection.crackScore,
                                          threshold: detection.decisionThreshold, modelVersion: detection.modelVersion)
                    LabeledContent("Classified", value: detection.createdAt.formatted(date: .abbreviated, time: .standard))
                } else {
                    Text("No AI result recorded.").foregroundStyle(.secondary)
                }
            }
            Section("Inspector verification") {
                if let verification = evidence.verification {
                    LabeledContent("Decision", value: verification.decision.displayName)
                    LabeledContent("Inspector classification", value: verification.confirmedLabel.displayName)
                    LabeledContent("Severity") {
                        StatusBadge(text: verification.severity.displayName, systemImage: "exclamationmark.triangle",
                                    tint: AEGISColor.severity(verification.severity))
                    }
                    if !verification.notes.isEmpty { Text(verification.notes) }
                    LabeledContent("Verified by", value: "\(verification.inspectorName), \(verification.verifiedAt.formatted(date: .abbreviated, time: .shortened))")
                } else {
                    Text("Not yet verified.").foregroundStyle(AEGISColor.pending)
                }
                if editable, evidence.primaryDetection != nil {
                    Button(evidence.verification == nil ? "Verify" : "Edit Verification") { editingVerification = true }
                        .accessibilityIdentifier("editVerificationButton")
                }
            }
            Section { AIAssistanceNotice() }
        }
        .navigationTitle("Evidence")
        .sheet(isPresented: $editingVerification) {
            NavigationStack { VerificationEditorView(evidence: evidence, onSaved: { editingVerification = false }) }
        }
    }
}

struct VerificationEditorView: View {
    let evidence: Evidence
    let onSaved: () -> Void
    @Environment(\.modelContext) private var context
    @AppStorage("inspectorName") private var defaultInspector = ""
    @State private var decision: VerificationDecision = .accepted
    @State private var modifiedLabel: CrackLabel = .crack
    @State private var severity: Severity = .notAssessed
    @State private var notes = ""
    @State private var inspectorName = ""
    @State private var errorMessage: String?

    var body: some View {
        Form {
            if let detection = evidence.primaryDetection {
                Section("AI result") {
                    ClassificationSummary(predictedLabel: detection.predictedLabel, crackScore: detection.crackScore,
                                          threshold: detection.decisionThreshold, modelVersion: detection.modelVersion)
                }
            }
            Section("Your decision") {
                Picker("Decision", selection: $decision) {
                    ForEach(VerificationDecision.allCases) { Text($0.displayName).tag($0) }
                }
                .pickerStyle(.inline)
                .labelsHidden()
                .accessibilityIdentifier("verificationDecisionPicker")
                if decision == .modified {
                    Picker("Classification", selection: $modifiedLabel) {
                        ForEach(CrackLabel.allCases) { Text($0.displayName).tag($0) }
                    }
                }
                Picker("Severity", selection: $severity) {
                    ForEach(Severity.allCases) { Text($0.displayName).tag($0) }
                }
                .accessibilityIdentifier("severityPicker")
            }
            Section("Notes") {
                TextField("Observations, extent, location on the asset…", text: $notes, axis: .vertical)
                    .lineLimit(3...8)
                    .accessibilityIdentifier("verificationNotesField")
                TextField("Inspector name", text: $inspectorName)
            }
            Section {
                Text("Your decision is stored separately from the AI result, which is never changed.")
                    .font(AEGISFont.caption).foregroundStyle(.secondary)
            }
            if let errorMessage { Section { Text(errorMessage).foregroundStyle(.red) } }
        }
        .navigationTitle("Verify Finding")
        .navigationBarTitleDisplayMode(.inline)
        .navigationBarBackButtonHidden(true)
        .toolbar {
            ToolbarItem(placement: .confirmationAction) {
                Button("Save", action: save)
                    .disabled(inspectorName.trimmingCharacters(in: .whitespaces).isEmpty)
                    .accessibilityIdentifier("saveVerificationButton")
            }
            ToolbarItem(placement: .cancellationAction) { Button("Later", action: onSaved) }
        }
        .onAppear {
            inspectorName = evidence.verification?.inspectorName ?? evidence.inspection?.inspectorName ?? defaultInspector
            if let v = evidence.verification {
                decision = v.decision; modifiedLabel = v.confirmedLabel; severity = v.severity; notes = v.notes
            }
        }
    }

    private func save() {
        do {
            try SwiftDataInspectionRepository(context: context)
                .verify(evidence, decision: decision, modifiedLabel: decision == .modified ? modifiedLabel : nil,
                        severity: severity, notes: notes, inspectorName: inspectorName)
            onSaved()
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

/// Loads an evidence image from the file store, downsampled for display.
struct EvidenceThumbnail: View {
    let evidence: Evidence
    let fileName: String
    let size: CGFloat
    @Environment(AppServices.self) private var services
    @Environment(\.displayScale) private var displayScale
    @State private var image: CGImage?
    @State private var failed = false

    var body: some View {
        Group {
            if let image {
                Image(uiImage: UIImage(cgImage: image)).resizable().scaledToFit()
            } else if failed {
                Image(systemName: "photo.badge.exclamationmark").foregroundStyle(.secondary)
            } else {
                ProgressView()
            }
        }
        .frame(width: size, height: size)
        .clipShape(RoundedRectangle(cornerRadius: AEGISRadius.small))
        .accessibilityLabel("Evidence image")
        .task(id: fileName) {
            guard let inspectionID = evidence.inspection?.id else { failed = true; return }
            do {
                image = try await services.fileStore.loadImage(named: fileName, inspectionID: inspectionID,
                                                               maxPixelSize: Int(size * displayScale))
            } catch {
                failed = true
            }
        }
    }
}
