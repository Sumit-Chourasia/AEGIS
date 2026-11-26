//
//  AssetViews.swift
//  AEGIS
//

import SwiftData
import SwiftUI

struct AssetListView: View {
    @Query(sort: \Asset.name) private var assets: [Asset]
    @State private var showingNewAsset = false

    var body: some View {
        Group {
            if assets.isEmpty {
                ContentUnavailableView {
                    Label("No assets", systemImage: "building.columns")
                } description: {
                    Text("Assets are the bridges, buildings and other structures you inspect.")
                } actions: {
                    Button("Add Asset") { showingNewAsset = true }.buttonStyle(.borderedProminent)
                }
            } else {
                List(assets) { asset in
                    NavigationLink(value: asset) { AssetRow(asset: asset) }
                }
            }
        }
        .navigationTitle("Assets")
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button { showingNewAsset = true } label: { Label("Add Asset", systemImage: "plus") }
                    .accessibilityIdentifier("addAssetButton")
            }
        }
        .sheet(isPresented: $showingNewAsset) { NavigationStack { AssetEditorView(asset: nil) } }
    }
}

struct AssetRow: View {
    let asset: Asset

    var body: some View {
        HStack(spacing: AEGISSpacing.m) {
            Image(systemName: asset.assetType.systemImage)
                .font(.title3)
                .foregroundStyle(AEGISColor.accent)
                .frame(width: 32)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: AEGISSpacing.xxs) {
                Text(asset.name).font(AEGISFont.sectionTitle)
                Text([asset.assetType.displayName, asset.locationDescription].filter { !$0.isEmpty }.joined(separator: " · "))
                    .font(AEGISFont.metadata)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Text("^[\(asset.inspections.count) inspection](inflect: true)")
                .font(AEGISFont.caption)
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
    }
}

/// Creates a new asset (`asset == nil`) or edits an existing one.
struct AssetEditorView: View {
    let asset: Asset?
    @Environment(\.modelContext) private var context
    @Environment(\.dismiss) private var dismiss
    @State private var name = ""
    @State private var type: AssetType = .bridge
    @State private var location = ""
    @State private var notes = ""
    @State private var errorMessage: String?

    var body: some View {
        Form {
            Section("Asset") {
                TextField("Name", text: $name)
                    .textInputAutocapitalization(.words)
                    .accessibilityIdentifier("assetNameField")
                Picker("Type", selection: $type) {
                    ForEach(AssetType.allCases) { Label($0.displayName, systemImage: $0.systemImage).tag($0) }
                }
                TextField("Location description", text: $location, axis: .vertical)
                    .accessibilityIdentifier("assetLocationField")
            }
            Section("Notes") {
                TextField("Notes", text: $notes, axis: .vertical).lineLimit(3...8)
            }
            if let errorMessage {
                Section { Text(errorMessage).foregroundStyle(.red) }
            }
        }
        .navigationTitle(asset == nil ? "New Asset" : "Edit Asset")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
            ToolbarItem(placement: .confirmationAction) {
                Button("Save", action: save)
                    .disabled(name.trimmingCharacters(in: .whitespaces).isEmpty)
                    .accessibilityIdentifier("saveAssetButton")
            }
        }
        .onAppear {
            guard let asset else { return }
            name = asset.name; type = asset.assetType; location = asset.locationDescription; notes = asset.notes
        }
    }

    private func save() {
        let repository = SwiftDataAssetRepository(context: context)
        do {
            if let asset {
                try repository.update(asset, name: name, type: type, locationDescription: location, notes: notes)
            } else {
                try repository.createAsset(name: name, type: type, locationDescription: location, notes: notes)
            }
            dismiss()
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

struct AssetDetailView: View {
    let asset: Asset
    @State private var showingEditor = false
    @State private var showingNewInspection = false

    private var inspections: [Inspection] { asset.inspections.sorted { $0.startedAt > $1.startedAt } }
    private var observations: [Evidence] { asset.inspections.flatMap(\.evidence) }
    /// Observations the inspector classified as a crack.
    private var verifiedCracks: Int { observations.filter { $0.observationStatus == .verifiedCrack }.count }
    /// AI "crack" results nobody has verified yet (awaiting, or closed without verification).
    private var unverifiedAICracks: Int {
        observations.filter {
            [.awaitingVerification, .closedUnverified].contains($0.observationStatus) && $0.primaryDetection?.predictedLabel == .crack
        }.count
    }

    var body: some View {
        List {
            Section {
                LabeledContent("Type", value: asset.assetType.displayName)
                if !asset.locationDescription.isEmpty { LabeledContent("Location", value: asset.locationDescription) }
                LabeledContent("Created", value: asset.createdAt.formatted(date: .abbreviated, time: .shortened))
                LabeledContent("Inspector-verified cracks", value: "\(verifiedCracks)")
                    .accessibilityIdentifier("assetVerifiedCracks")
                LabeledContent("Unverified AI crack results", value: "\(unverifiedAICracks)")
                    .accessibilityIdentifier("assetUnverifiedAICracks")
                if !asset.notes.isEmpty { Text(asset.notes).font(AEGISFont.metadata) }
            }
            Section("Inspections") {
                Button { showingNewInspection = true } label: {
                    Label("Start Inspection", systemImage: "plus.circle.fill")
                }
                .accessibilityIdentifier("startInspectionButton")
                ForEach(inspections) { inspection in
                    NavigationLink(value: inspection) { InspectionRow(inspection: inspection, showsAsset: false) }
                        .accessibilityIdentifier("inspectionRow")
                }
            }
        }
        .navigationTitle(asset.name)
        .toolbar {
            ToolbarItem(placement: .primaryAction) { Button("Edit") { showingEditor = true } }
        }
        .sheet(isPresented: $showingEditor) { NavigationStack { AssetEditorView(asset: asset) } }
        .sheet(isPresented: $showingNewInspection) { NavigationStack { InspectionEditorView(asset: asset) } }
    }
}
