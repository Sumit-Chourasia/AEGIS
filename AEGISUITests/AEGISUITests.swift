//
//  AEGISUITests.swift
//  AEGISUITests
//
//  Created by Sumit Chourasia on 21/11/26.
//
//  Runs against an isolated in-memory store (launch argument) so the simulator's saved data
//  is never touched. Photo import is verified separately on a simulator session because the
//  system photo picker runs out of process. Elements are found by accessibility identifier;
//  LabeledContent rows expose "Title, value" as one combined label, so values are checked
//  inside that label.
//

import XCTest

@MainActor
final class AEGISUITests: XCTestCase {
    private var app: XCUIApplication!

    override func setUp() async throws {
        continueAfterFailure = false
        app = XCUIApplication()
        app.launchArguments += ["-AEGISUITestingIsolatedStore"]
    }

    /// Opens a section from the tab bar (iPhone) or the sidebar (iPad).
    private func open(_ title: String, sidebarID: String) {
        let tab = app.tabBars.buttons[title]
        if tab.waitForExistence(timeout: 3) { tab.tap(); return }
        let row = element("sidebar-\(sidebarID)")
        XCTAssertTrue(row.waitForExistence(timeout: 5), "neither a tab nor a sidebar row for \(title)")
        row.tap()
    }

    /// Any element with this identifier (LabeledContent rows are not always static texts).
    private func element(_ identifier: String) -> XCUIElement {
        app.descendants(matching: .any).matching(identifier: identifier).firstMatch
    }

    private func assertText(of identifier: String, contains expected: String, timeout: TimeInterval = 5,
                            file: StaticString = #filePath, line: UInt = #line) {
        let target = element(identifier)
        XCTAssertTrue(target.waitForExistence(timeout: timeout), "\(identifier) not found", file: file, line: line)
        let text = [target.label, target.value as? String ?? ""].joined(separator: " ")
        XCTAssertTrue(text.contains(expected), "\(identifier) shows '\(text)', expected '\(expected)'", file: file, line: line)
    }

    private func createAssetAndStartInspection(asset: String, inspector: String) {
        open("Assets", sidebarID: "assets")
        XCTAssertTrue(app.staticTexts["No assets"].waitForExistence(timeout: 5))

        app.buttons["addAssetButton"].tap()
        let name = app.textFields["assetNameField"]
        XCTAssertTrue(name.waitForExistence(timeout: 5))
        XCTAssertFalse(app.buttons["saveAssetButton"].isEnabled)          // name required
        name.tap()
        name.typeText(asset)
        app.buttons["saveAssetButton"].tap()

        let row = app.buttons.containing(NSPredicate(format: "label CONTAINS %@", asset)).firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 5))
        XCTAssertTrue(row.label.contains("0 inspections"), "asset row shows '\(row.label)'")
        row.tap()

        app.buttons["startInspectionButton"].tap()
        let inspectorField = app.textFields["inspectorNameField"]
        XCTAssertTrue(inspectorField.waitForExistence(timeout: 5))
        inspectorField.tap()
        inspectorField.typeText(inspector)
        app.buttons["startInspectionConfirmButton"].tap()

        // The inspection row, not the "Start Inspection" button above it.
        let inspectionRow = app.buttons["inspectionRow"]
        XCTAssertTrue(inspectionRow.waitForExistence(timeout: 5))
        inspectionRow.tap()
        assertText(of: "inspectionInspectorValue", contains: inspector)
    }

    func testCreateAssetStartInspectionAndSeeEvidenceEntryPoint() throws {
        app.launch()
        createAssetAndStartInspection(asset: "UITest Bridge", inspector: "UITest Inspector")
        XCTAssertTrue(app.staticTexts["AI-assisted crack classification. Requires inspector verification."].exists)
        let addEvidence = app.buttons["addEvidenceMenu"]
        XCTAssertTrue(addEvidence.exists)
        addEvidence.tap()
        XCTAssertTrue(app.buttons["Choose from Photos"].waitForExistence(timeout: 5))
    }

    func testInspectionWithoutPendingObservationsCanBeCompletedAndIsReadOnly() throws {
        app.launch()
        createAssetAndStartInspection(asset: "UITest Wall", inspector: "UITest Inspector")
        XCTAssertFalse(element("pendingVerificationFooter").exists)
        let complete = app.buttons["completeInspectionButton"]
        if !complete.isHittable { app.swipeUp() }
        XCTAssertTrue(complete.isEnabled)
        complete.tap()
        let confirm = app.buttons.matching(NSPredicate(format: "label == %@", "Complete Inspection"))
            .allElementsBoundByIndex.first { $0.identifier != "completeInspectionButton" }
        XCTAssertNotNil(confirm)
        confirm?.tap()
        XCTAssertTrue(complete.waitForNonExistence(timeout: 5))            // read-only now
        XCTAssertFalse(app.buttons["addEvidenceMenu"].exists)
    }

    func testObservationListIsReachableFromTheDashboard() throws {
        app.launch()
        open("Assets", sidebarID: "assets")
        app.buttons["addAssetButton"].tap()
        let name = app.textFields["assetNameField"]
        XCTAssertTrue(name.waitForExistence(timeout: 5))
        name.tap()
        name.typeText("UITest Culvert")
        app.buttons["saveAssetButton"].tap()
        open("Dashboard", sidebarID: "dashboard")
        let link = app.buttons["observationsLink"]
        XCTAssertTrue(link.waitForExistence(timeout: 5))
        link.tap()
        XCTAssertTrue(app.staticTexts["No observations"].waitForExistence(timeout: 5))
    }

    func testModelInformationShowsTheBundledModelAndThreshold() throws {
        app.launch()
        open("AI Model", sidebarID: "model")
        assertText(of: "modelStatusValue", contains: "On-device model loaded", timeout: 15)
        assertText(of: "modelVersionValue", contains: "mobilenet_v3_large_v1-fp32")
        assertText(of: "decisionThresholdValue", contains: "0.21")
    }

    func testMissingModelPackageIsReportedAsUnavailable() throws {
        app.launchArguments += ["-AEGISUITestingMissingModel"]
        app.launch()
        open("AI Model", sidebarID: "model")
        assertText(of: "modelStatusValue", contains: "is not included in this build", timeout: 15)
        assertText(of: "modelStatusValue", contains: "no classification can be produced")
        XCTAssertFalse(app.staticTexts["On-device model loaded"].exists)
    }
}
