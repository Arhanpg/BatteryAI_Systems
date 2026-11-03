from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether

OUT = Path(__file__).resolve().parent / "output" / "pdf" / "EV_Battery_Phase5_to_Phase7_Engineering_Report.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

NAVY = colors.HexColor("#0B1F3A")
BLUE = colors.HexColor("#1769AA")
TEAL = colors.HexColor("#00796B")
LIGHT = colors.HexColor("#F3F7FB")
MID = colors.HexColor("#DCE7F1")
AMBER = colors.HexColor("#FFF4D6")
RED = colors.HexColor("#9B1C1C")
GREEN = colors.HexColor("#1E7A45")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=26, leading=31, textColor=NAVY, spaceAfter=10))
styles.add(ParagraphStyle(name="Subtitle", parent=styles["Normal"], fontName="Helvetica", fontSize=11, leading=16, textColor=colors.HexColor("#40526B"), spaceAfter=18))
styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=NAVY, spaceBefore=8, spaceAfter=8))
styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=BLUE, spaceBefore=9, spaceAfter=5))
styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.4, leading=13.4, spaceAfter=6, textColor=colors.HexColor("#1D2939")))
styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontName="Helvetica", fontSize=8.1, leading=10.5, spaceAfter=4, textColor=colors.HexColor("#475467")))
styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=10, leading=14, textColor=NAVY, backColor=LIGHT, borderColor=MID, borderWidth=.6, borderPadding=9, spaceBefore=7, spaceAfter=10))
styles.add(ParagraphStyle(name="Caption", parent=styles["BodyText"], fontName="Helvetica-Oblique", fontSize=7.8, leading=10, textColor=colors.HexColor("#667085"), spaceAfter=6))

def P(text, style="Bodyx"):
    return Paragraph(text, styles[style])

def bullets(items):
    return [P("&bull; " + item, "Bodyx") for item in items]

def section(title, paragraphs=None, bullet_items=None):
    items = [P(title, "H1x")]
    if paragraphs:
        items += [P(x) for x in paragraphs]
    if bullet_items:
        items += bullets(bullet_items)
    return items

def table(headers, rows, widths, small=False):
    style_name = "Small" if small else "Bodyx"
    data = [[P(f"<b>{h}</b>", "Small") for h in headers]]
    for row in rows:
        data.append([P(str(cell), style_name) for cell in row])
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), NAVY), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("VALIGN", (0,0), (-1,-1), "TOP"), ("GRID", (0,0), (-1,-1), .35, MID),
        ("BACKGROUND", (0,1), (-1,-1), colors.white), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, LIGHT]),
        ("LEFTPADDING", (0,0), (-1,-1), 5), ("RIGHTPADDING", (0,0), (-1,-1), 5),
        ("TOPPADDING", (0,0), (-1,-1), 5), ("BOTTOMPADDING", (0,0), (-1,-1), 5),
    ]))
    return t

def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(MID); canvas.line(18*mm, 15*mm, 192*mm, 15*mm)
    canvas.setFont("Helvetica", 7.8); canvas.setFillColor(colors.HexColor("#667085"))
    canvas.drawString(18*mm, 9.5*mm, "EV Battery Intelligence - Phase 5 to Phase 7 Engineering Report")
    canvas.drawRightString(192*mm, 9.5*mm, f"Page {doc.page}")
    canvas.restoreState()

story=[]
story += [Spacer(1, 23*mm), P("EV Battery Intelligence", "TitleCustom"), P("Phase 5-7 Deployment, API, and Shadow-Pilot Engineering Report", "TitleCustom"),
          P("Scope: hardware-aware deployment optimization, Battery Intelligence API construction, and shadow-pilot readiness. The predictive models are intentionally treated as black boxes. This report does not describe network architecture, training mathematics, or model equations.", "Subtitle"),
          P("Executive conclusion", "H1x"),
          P("The project moved from a trained battery-health research prototype to a measurable deployment package and a local decision-support service. The best complete-telemetry deployment profile is the foundation model on RTX 3050 GPU FP16. For incomplete telemetry, the product routes requests to the Phase 4 partial-robust model. The project is ready for a controlled shadow pilot, not for automatic safety, warranty, or component-replacement decisions."),
          P("<b>Verified Phase 5 winner:</b> foundation LSTM, GPU FP16 - 294.4 KiB serialized state, 0.86 ms single-request latency, 1,162 predictions/second, SOH MAE 1.38 percentage points, and RUL MAE 46.39 cycles.", "Callout"),
          Spacer(1, 8*mm), P("Document boundaries", "H2x")]
story += bullets([
    "Included: FP16, INT8, pruning, ONNX export, API contracts, storage/audit design, telemetry routing, shadow-pilot outputs, and measured before/after effects.",
    "Excluded: mathematical derivations, neural-network layer explanations, equations, training-loss mathematics, and any claim of production safety certification.",
    "Evidence base: saved Phase 4, Phase 5, Phase 6, and Phase 7 artifacts generated in the local project workspace.",
])
story.append(PageBreak())

story += section("1. Phase 5 - Deployment and compression objective", [
    "Phase 5 did not retrain the battery-health models. It used the completed, frozen model checkpoints as deployment candidates and measured how storage format and execution hardware changed practical behavior.",
    "The same held-out evaluation set was used for every measured deployment variant: 21,017 prediction sequences. This makes the accuracy comparison meaningful. A model was not accepted merely because it became smaller or faster.",
])
story += [P("What was tested", "H2x")]
story += bullets([
    "Foundation model: the best candidate when a complete recent telemetry history is available.",
    "Partial-robust model: the candidate intended for incomplete charge/telemetry histories.",
    "CPU FP32: standard full-precision inference reference.",
    "GPU FP32 and GPU FP16: RTX 3050 deployment measurements.",
    "CPU dynamic INT8: compact integer-weight deployment experiment.",
    "Magnitude pruning: sparsity experiment to determine whether removing small weights produced a useful deployment benefit.",
    "ONNX export: portable-format package for a future hardware runtime such as ONNX Runtime or a vendor SDK.",
])
story += [P("How to read the reported error", "H2x"), P("SOH is expressed on a normalized 0-1 scale. Therefore an SOH MAE of 0.01376 is approximately a 1.376 percentage-point average absolute health error. RUL is reported in cycles, not percentage, because battery life differs greatly across protocols and sources."), PageBreak()]

story += section("2. Phase 5 - Before and after: deployment results", [
    "The following results are the full held-out-test measurements. Serialized model size refers to the saved model state for that execution precision. Latency refers to one online prediction request with a 32-cycle history.",
])
story.append(table(
    ["Candidate / format", "SOH error", "RUL error", "Size", "Latency", "Decision"],
    [
        ["Foundation - CPU FP32", "1.38% MAE, R2 0.9506", "46.39 cycles", "583.0 KiB", "1.28 ms", "Reliable CPU reference"],
        ["Foundation - GPU FP16", "1.38% MAE, R2 0.9506", "46.39 cycles", "294.4 KiB", "0.86 ms", "Best complete-telemetry deployment"],
        ["Foundation - CPU INT8", "1.56% MAE, R2 0.9368", "47.95 cycles", "188.7 KiB", "3.41 ms", "Use only when compact storage matters"],
        ["Foundation - pruned", "2.10% MAE, R2 0.9375", "71.93 cycles", "583.0 KiB", "1.58 ms", "Rejected"],
        ["Partial-robust - GPU FP16", "1.48% MAE, R2 0.9547", "50.33 cycles", "294.4 KiB", "1.08 ms", "Route incomplete telemetry here"],
        ["Partial-robust - CPU INT8", "1.66% MAE, R2 0.9466", "49.37 cycles", "188.7 KiB", "3.32 ms", "Compact fallback, not latency winner"],
    ], [39*mm, 34*mm, 27*mm, 23*mm, 22*mm, 35*mm], small=True))
story += [Spacer(1, 5*mm), P("The 147,655-parameter model was deliberately compact. It is not a huge modern AI model; it is an edge-oriented battery workload. The project complexity comes from robust data handling, cross-source validation, uncertainty controls, partial telemetry behavior, and hardware-aware evaluation rather than an unnecessarily large parameter count.", "Callout"), PageBreak()]

story += section("3. FP16 deployment: what changed and why it was selected", [
    "FP16 deployment keeps the same learned behavior while storing and executing the model with reduced numerical precision on the RTX 3050 GPU. It was evaluated rather than assumed to be safe.",
])
story += [P("Measured before and after", "H2x")]
story += bullets([
    "Before: GPU FP32 foundation model used about 582.7 KiB of serialized state and achieved 1.38% SOH MAE.",
    "After: GPU FP16 used 294.4 KiB, a 49.5% size reduction, while maintaining the same 1.38% SOH MAE and the same 46.39-cycle RUL MAE at reporting precision.",
    "Latency improved from 1.28 ms in the CPU FP32 reference to 0.86 ms on GPU FP16.",
    "Throughput reached 1,162 single-request predictions per second. In fleet-style batches, GPU FP16 reached roughly 27,744 predictions per second.",
])
story += [P("Why this is the selected complete-telemetry deployment", "H2x"), P("It has the best overall balance of measured health error, RUL error, compact storage, and online latency on the available RTX 3050. It is not a claim that FP16 is best on every device. A future NPU, gateway, or MCU must be measured on its own runtime."), PageBreak()]

story += section("4. INT8 quantization: what was done and what changed", [
    "Dynamic INT8 quantization was applied as a CPU deployment experiment. The goal was not to claim universal speed improvement. The goal was to test whether a smaller model package could retain acceptable battery-health outputs.",
])
story += [P("Implementation approach", "H2x")]
story += bullets([
    "A copy of each frozen candidate was converted with PyTorch dynamic INT8 quantization for CPU execution.",
    "The converted model was saved separately from the original FP32 checkpoint.",
    "Both original and INT8 versions were evaluated over every held-out sequence, not on a tiny sample.",
    "The test recorded SOH error, RUL error, state size, latency, and throughput before selecting or rejecting a deployment option.",
])
story += [P("Foundation model: measured effect", "H2x")]
story += bullets([
    "Size fell from 583.0 KiB to 188.7 KiB. This is a 67.6% reduction in serialized state size.",
    "SOH MAE moved from 1.38% to 1.56%. The average health error increased by about 0.18 percentage points.",
    "RUL MAE moved from 46.39 cycles to 47.95 cycles.",
    "On this Ryzen/PyTorch CPU setup, latency became slower: 1.28 ms to 3.41 ms. Therefore INT8 is not the speed winner on this laptop.",
])
story += [P("Operational decision", "H2x"), P("INT8 is retained as a compact-storage option for a memory-constrained future gateway. It is not selected for low-latency CPU inference on the measured laptop. GPU INT8/TensorRT, NPU INT8, MCU execution, and power consumption were not claimed because that target hardware was not available for measurement."), PageBreak()]

story += section("5. Pruning: what was done and why it was rejected", [
    "Pruning was implemented as a measured sparsity experiment. It was not kept merely because pruning is popular in deployment literature.",
])
story += [P("Implementation approach", "H2x")]
story += bullets([
    "Thirty percent magnitude pruning was applied to eligible convolution and linear components.",
    "The recurrent portion was not structurally pruned. As a result, only 5.6% of the entire model state became zero after considering all parameters.",
    "The resulting checkpoint was still stored as a dense state file. Therefore storage size did not fall below the FP32 reference.",
    "The pruned version was benchmarked and evaluated on the complete held-out test set, just like FP16 and INT8.",
])
story += [P("Measured effect", "H2x")]
story += bullets([
    "Foundation SOH MAE worsened from 1.38% to 2.10%.",
    "Foundation RUL MAE worsened from 46.39 cycles to 71.93 cycles.",
    "Serialized size remained approximately 583.0 KiB because a dense storage format does not compress zeros automatically.",
    "CPU latency did not improve enough to justify the quality loss.",
])
story += [P("Engineering conclusion", "Callout"), P("Pruning is an implemented and documented negative result: for this compact recurrent workload and dense runtime, the tested form of pruning is not a good deployment choice. A future structured-pruning or vendor-specific sparse-accelerator experiment would be a separate engineering task."), PageBreak()]

story += section("6. ONNX packaging and deployment boundaries", [
    "Both candidates were exported to ONNX successfully. ONNX is a portability artifact, not proof that every hardware runtime will deliver the same latency or accuracy.",
])
story += bullets([
    "Foundation ONNX graph file: approximately 95.6 KiB, with external weights stored alongside it.",
    "Partial-robust ONNX graph file: approximately 95.6 KiB, with external weights stored alongside it.",
    "The complete ONNX package includes the graph plus its external data file, so the graph-file size alone must not be presented as total model storage.",
    "Measured hardware evidence exists only for the Ryzen CPU and RTX 3050 GPU in this project.",
    "No claim is made for NPU, MCU, TensorRT INT8, automotive gateway, energy consumption, thermal behavior, or production functional safety.",
])
story += [P("Deployment routing policy", "H2x"), P("The product does not always choose one model. It routes complete 32-cycle histories to the foundation model, because that is the best full-telemetry deployment candidate. It routes incomplete histories to the partial-robust model, because that model was specifically tested to degrade less severely when data is incomplete."), PageBreak()]

story += section("7. Phase 6 - Battery Intelligence API", [
    "Phase 6 turns saved model artifacts into a locally runnable decision-support service. It is a software product layer, not a web page or a notebook-only demonstration.",
])
story += [P("API input contract", "H2x")]
story += bullets([
    "Each prediction accepts a battery ID, source name, and at least 32 ordered cycle records.",
    "Each cycle uses the 40 Phase-1-compatible physical features and one 128-point voltage curve.",
    "The API accepts a telemetry-completeness flag. Any incomplete cycle triggers routing to the partial-robust model.",
    "Input validation rejects curves that do not contain exactly 128 finite values and requests that do not contain the required cycle history.",
])
story += [P("API outputs", "H2x")]
story += bullets([
    "SOH estimate.", "RUL estimate in cycles.", "95% confidence interval.", "Predictive uncertainty indicator.", "Out-of-distribution score and calibration-required flag.", "Recommended action tier.", "Fault-signature hypothesis, explicitly not component diagnosis.", "Model version and routing policy used for the request.",
])
story += [P("Available service endpoints", "H2x")]
story.append(table(["Endpoint", "Purpose"], [
    ["/health", "Service status and router version."], ["/v1/models", "Model registry, feature contract, and limitations."],
    ["/v1/predict", "Black-box prediction without writing an audit event."], ["/v1/telemetry", "Ingest telemetry, produce a prediction, and write audit records."],
    ["/v1/fleet/summary", "Prediction count, OOD abstentions, and action distribution."], ["/v1/batteries/{battery_id}/history", "Recent prediction and action history for one battery."],
], [57*mm, 117*mm], small=True))
story += [Spacer(1,4*mm), P("A request to the root path <b>/</b> returns 404 by design. The API is intended to be consumed through its documented endpoints or through <b>/docs</b> during development.", "Callout"), PageBreak()]

story += section("8. Phase 6 - Data governance and audit design", [
    "The API stores operational events locally in SQLite. It keeps telemetry events and predictions separate so a prediction can be traced back to the request that produced it.",
])
story += bullets([
    "Model registry: records the selected model files, input contract, OOD reference, calibration artifacts, and operating limits.",
    "SQLite database: stores telemetry events, predictions, action decisions, OOD status, and fault-signature outputs.",
    "Hash-linked event logging: each telemetry event records its payload hash, the previous event hash, and its own event hash. This creates tamper-evident local sequencing.",
    "Fleet summary: supports operations-level counts of predictions, OOD abstentions, and recommended actions.",
    "Battery history: supports investigation of one battery's predictions over time.",
])
story += [P("Strict boundary", "H2x"), P("This local audit chain is useful engineering groundwork. It is not yet a government battery passport, a blockchain system, a legally compliant record-retention program, or a secure multi-tenant cloud service. Security hardening, authentication, encryption, role-based access, and external audit anchoring are future product work."), PageBreak()]

story += section("9. Phase 7 - Shadow-pilot readiness", [
    "Phase 7 prepares the technical package required before approaching an OEM, fleet, swap operator, or service network. It deliberately distinguishes a shadow pilot from a real field deployment.",
])
story += [P("What was created", "H2x")]
story += bullets([
    "OEM/fleet pilot intake template with operational and BMS/CAN fields.",
    "Pilot data contract listing required identity, pack configuration, telemetry, charging, service, and ground-truth capacity fields.",
    "Shadow-pilot protocol that prevents automated warranty or safety decisions during the evaluation period.",
    "Acceptance gates for data quality, stable battery identity, periodic verified outcomes, weekly OOD review, and authorized data sharing.",
    "A report based on 21,017 held-out public-data predictions across 32 cells with sufficient 32-cycle history.",
])
story += [P("Shadow-pilot action distribution", "H2x")]
story.append(table(["Action", "Count", "Share", "Meaning"], [
    ["Healthy / continue monitoring", "17,273", "82.2%", "No immediate review signal under this public-data simulation."],
    ["Manual review - uncertainty high", "3,290", "15.7%", "Do not treat the black-box prediction as sufficient evidence."],
    ["Monitor degradation", "307", "1.5%", "Track health trend and confirm using service telemetry."],
    ["Abstain - calibration required", "147", "0.7%", "Telemetry appears outside the expected training distribution."],
], [49*mm, 22*mm, 20*mm, 83*mm], small=True))
story += [Spacer(1,4*mm), P("The shadow report is evidence that the product workflow executes correctly on held-out laboratory data. It is <b>not</b> evidence that a customer field pilot, production deployment, component-fault validation, or commercial OEM integration has occurred.", "Callout"), PageBreak()]

story += section("10. What a real pilot must do next", [
    "The next step is external validation, not another synthetic benchmark. A pilot partner must authorize telemetry access and make verified outcomes available.",
])
story += [P("Minimum operational workflow", "H2x")]
story += bullets([
    "Enroll at least 100 batteries for a minimum 90-day shadow period.",
    "Collect BMS/CAN data with stable pack and vehicle identifiers, firmware version, chemistry/configuration, voltage/current/temperature/SOC, charge-session data, and service records.",
    "Where feasible, obtain independently measured capacity or verified service outcomes for calibration and comparison.",
    "Run the system in shadow mode: record predictions and recommendations, but do not trigger automatic customer, warranty, safety, or service decisions.",
    "Review abstentions, missing telemetry, OOD events, prediction drift, and service discrepancies every week.",
    "Calibrate a customer-specific version only after the data-quality and outcome-evidence gates are passed.",
])
story += [P("Claims that must not be made before field validation", "H2x")]
story += bullets([
    "The system identifies a specific damaged cell, component, or BMS fault.",
    "The system works universally across every two-wheeler OEM battery pack.",
    "The system is safety-certified or may autonomously approve/reject warranty actions.",
    "Public lab-cell accuracy equals real Indian fleet performance.",
])
story += [P("Final engineering position", "Callout"), P("The completed work is a credible end-to-end engineering prototype: measured deployment trade-offs, compact packaging, routed API inference, uncertainty-aware decisions, audit logging, and field-pilot readiness. The remaining barrier is not missing software. It is obtaining authorized real pack telemetry and outcome labels for calibration and validation."), Spacer(1, 4*mm), P("Prepared from local project artifacts. All numbers reflect the completed evaluation outputs available in the workspace.", "Caption")]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18*mm, rightMargin=18*mm, topMargin=16*mm, bottomMargin=20*mm, title="EV Battery Phase 5 to Phase 7 Engineering Report", author="Arhan Ghosarwade")
doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
print(OUT)
