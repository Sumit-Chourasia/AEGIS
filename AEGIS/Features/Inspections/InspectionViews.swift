//
//  InspectionViews.swift
//  AEGIS
//

import PhotosUI
import SwiftData
import SwiftUI

struct InspectionListView: View {
    @Query(sort: \Inspection.startedAt, order: .reverse) private var inspections: [Inspection]

    var body: some View {
        Group {
            if inspections.isEmpty {
                ContentUnavailableView("No inspections", systemImage: "checklist",
                                       description: Text("Open an asset and choose Start Inspection."))
            } else {
                List {
                    ForEach(InspectionStatus.allCases, id: \.self) { status in
                        let items = inspections.filter { $0.status == status }
                        if !items.isEmpty {
                            Section(status.displayName) {
                                ForEach(items) { inspection in
                                    NavigationLink(value: inspection) { InspectionRow(inspection: inspection) }
                                }
                            }
                        }
                    }
                }
            }
        }
        .navigationTitle("Inspections")
    }
}

struct InspectionRow: View {
    let inspection: Inspection
    var showsAsset = true

    var body: some View {
        VStack(alignment: .leading, spacing: AEGISSpacing.xs) {
            Text(inspection.title).font(AEGISFont.sectionTitle)
            StatusBadge(text: inspection.status.displayName,
                        systemImage: inspection.status == .inProgress ? "clock" : "checkmark.seal",
                        tint: inspection.status == .inProgress ? AEGISColor.pending : AEGISColor.verified)
            Text([showsAsset ? inspection.asset?.name : nil,
                  inspection.startedAt.formatted(date: .abbreviated, time: .shortened),
                  "\(inspection.evidence.count) evidence"].compactMap { $0 }.joined(separator: " · "))
                .font(AEGISFont.metadata)
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
    }
}

struct InspectionEditorView: View {
    let asset: Asset
    @Environment(\.modelContext) private var context
    @Environment(\.dismiss) private var dismiss
    @AppStorage("inspectorName") private var inspectorName = ""
    @State private var title = ""
    @State private var notes = ""
    @State private var errorMessage: String?

    var body: some View {
        Form {
            Section("Inspection") {
                LabeledContent("Asset", value: asset.name)
                TextField("Title", text: $title).accessibilityIdentifier("inspectionTitleField")
                TextField("Inspector name", text: $inspectorName)
                    .textContentType(.name)
                    .accessibilityIdentifier("inspectorNameField")
            }
            Section("Notes") { TextField("Scope, weather, access…", text: $notes, axis: .vertical).lineLimit(3...8) }
            if let errorMessage { Section { Text(errorMessage).foregroundStyle(.red) } }
        }
        .navigationTitle("Start Inspection")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
            ToolbarItem(placement: .confirmationAction) {
                Button("Start") {
                    do {
                        try SwiftDataInspectionRepository(context: context)
                            .startInspection(for: asset, title: title, inspectorName: inspectorName, notes: notes)
                        dismiss()
                    } catch { errorMessage = error.localizedDescription }
                }
                .disabled(title.trimmingCharacters(in: .whitespaces).isEmpty || inspectorName.trimmingCharacters(in: .whitespaces).isEmpty)
                .accessibilityIdentifier("startInspectionConfirmButton")
            }
        }
        .onAppear {
            if title.isEmpty { title = "Inspection \(Date.now.formatted(date: .abbreviated, time: .omitted))" }
        }
    }
}

struct InspectionDetailView: View {
    let inspection: Inspection
    @Environment(\.modelContext) private var context
    @State private var notes = ""
    @State private var pickerItem: PhotosPickerItem?
    @State private var showingPhotoPicker = false
    @State private var showingCamera = false
    @State private var capture: CapturedPhoto?
    @State private var confirmComplete = false
    @State private var errorMessage: String?

    private var editable: Bool { inspection.status == .inProgress }

    var body: some View {
        List {
            Section {
                LabeledContent("Asset", value: inspection.asset?.name ?? "—")
                LabeledContent("Inspector", value: inspection.inspectorName)
                    .accessibilityIdentifier("inspectionInspectorValue")
                LabeledContent("Started", value: inspection.startedAt.formatted(date: .abbreviated, time: .shortened))
                if let completed = inspection.completedAt {
                    LabeledContent("Completed", value: completed.formatted(date: .abbreviated, time: .shortened))
                }
                HStack {
                    Text("Status")
                        .alignmentGuide(.listRowSeparatorLeading) { _ in 0 }
                    Spacer()
                    StatusBadge(text: inspection.status.displayName,
                                systemImage: editable ? "clock" : "checkmark.seal",
                                tint: editable ? AEGISColor.pending : AEGISColor.verified)
                }
            }
            Section("Notes") {
                if editable {
                    TextField("Inspection notes", text: $notes, axis: .vertical)
                        .lineLimit(2...6)
                        .onSubmit(saveNotes)
                    if notes != inspection.notes { Button("Save Notes", action: saveNotes) }
                } else {
                    Text(inspection.notes.isEmpty ? "No notes" : inspection.notes).foregroundStyle(.secondary)
                }
            }
            Section {
                if inspection.evidence.isEmpty {
                    Text(editable ? "Add a photo, select a region and run the crack classifier." : "No evidence recorded.")
                        .foregroundStyle(.secondary)
                }
                ForEach(inspection.sortedEvidence) { item in
                    NavigationLink(value: item) { EvidenceRow(evidence: item) }
                }
            } header: {
                Text("Evidence")
            } footer: {
                AIAssistanceNotice(compact: true)
            }
            if let errorMessage { Section { Text(errorMessage).foregroundStyle(.red) } }
            if editable {
                let pending = inspection.evidenceAwaitingVerification
                if !pending.isEmpty {
                    Section {
                        ForEach(pending) { item in
                            NavigationLink(value: item) { EvidenceRow(evidence: item) }
                                .accessibilityIdentifier("pendingEvidenceRow")
                        }
                    } header: {
                        Label("Needs verification", systemImage: ObservationStatus.awaitingVerification.systemImage)
                    } footer: {
                        Text("^[\(pending.count) observation](inflect: true) still awaiting verification. Open each one and choose Verify before completing the inspection.")
                            .accessibilityIdentifier("pendingVerificationFooter")
                    }
                }
                Section {
                    Button("Complete Inspection", role: .destructive) { confirmComplete = true }
                        .disabled(!pending.isEmpty)
                        .accessibilityIdentifier("completeInspectionButton")
                        // Attached to the button so the dialog (a popover where space allows) points at it.
                        .confirmationDialog("Complete this inspection?", isPresented: $confirmComplete, titleVisibility: .visible) {
                            Button("Complete Inspection", role: .destructive) {
                                do { try SwiftDataInspectionRepository(context: context).complete(inspection) }
                                catch { errorMessage = error.localizedDescription }
                            }
                            Button("Cancel", role: .cancel) {}
                        } message: {
                            Text("A completed inspection is read-only. Evidence and verifications can no longer be changed.")
                        }
                } footer: {
                    if !pending.isEmpty { Text("Available once every observation is verified.") }
                }
            }
        }
        .navigationTitle(inspection.title)
        .toolbar {
            if editable {
                ToolbarItem(placement: .primaryAction) {
                    Menu {
                        Button { showingCamera = true } label: { Label("Take Photo", systemImage: "camera") }
                            .disabled(!CameraPicker.isAvailable)
                        // A PhotosPicker inside a Menu is dismissed with the menu, so the menu
                        // item only sets a flag and the picker is presented by the view.
                        Button { showingPhotoPicker = true } label: {
                            Label("Choose from Photos", systemImage: "photo.on.rectangle")
                        }
                    } label: {
                        Label("Add Evidence", systemImage: "plus")
                    }
                    .accessibilityIdentifier("addEvidenceMenu")
                }
            }
        }
        .onAppear { notes = inspection.notes }
        .photosPicker(isPresented: $showingPhotoPicker, selection: $pickerItem, matching: .images)
        .onChange(of: pickerItem) { _, item in
            guard let item else { return }
            Task { await loadPickedPhoto(item) }
        }
        .fullScreenCover(isPresented: $showingCamera) {
            CameraPicker { image in
                showingCamera = false
                if let image { prepareCapture(image, source: .camera) }
            }
            .ignoresSafeArea()
        }
        .sheet(item: $capture) { photo in
            NavigationStack { EvidenceCaptureFlow(inspection: inspection, photo: photo) }
                .interactiveDismissDisabled()
        }
    }

    private func saveNotes() {
        do { try SwiftDataInspectionRepository(context: context).updateNotes(inspection, notes: notes) }
        catch { errorMessage = error.localizedDescription }
    }

    private func loadPickedPhoto(_ item: PhotosPickerItem) async {
        defer { pickerItem = nil }
        do {
            guard let data = try await item.loadTransferable(type: Data.self),
                  let upright = ImagePreprocessor.uprightCGImage(fromImageData: data) else {
                errorMessage = "The selected photo could not be read."
                return
            }
            capture = CapturedPhoto(image: upright, source: .photoLibrary)
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func prepareCapture(_ image: UIImage, source: EvidenceSource) {
        guard let upright = ImagePreprocessor.uprightCGImage(from: image) else {
            errorMessage = "The photo could not be prepared."
            return
        }
        capture = CapturedPhoto(image: upright, source: source)
    }
}

struct EvidenceRow: View {
    let evidence: Evidence

    var body: some View {
        HStack(spacing: AEGISSpacing.m) {
            EvidenceThumbnail(evidence: evidence, fileName: evidence.regionFileName, size: 56)
            VStack(alignment: .leading, spacing: AEGISSpacing.xs) {
                if let detection = evidence.primaryDetection {
                    StatusBadge(text: "AI: \(detection.predictedLabel.displayName)", systemImage: "cpu",
                                tint: AEGISColor.aiContent)
                }
                if let verification = evidence.verification {
                    StatusBadge(text: "Inspector: \(verification.confirmedLabel.displayName) · \(verification.severity.displayName)",
                                systemImage: "person.fill.checkmark", tint: AEGISColor.verified)
                } else {
                    let status = evidence.observationStatus      // awaiting, or closed without verification
                    StatusBadge(text: status.displayName, systemImage: status.systemImage, tint: AEGISColor.pending)
                }
                Text(evidence.capturedAt.formatted(date: .omitted, time: .shortened))
                    .font(AEGISFont.caption).foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
    }
}
