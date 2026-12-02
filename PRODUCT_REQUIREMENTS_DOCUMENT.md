# Product Requirements Document (PRD)
## Smart Traffic Enforcement System

**Version:** 1.0  
**Date:** December 2026  
**Status:** Active Development  
**Product Owner:** Traffic Enforcement Authority

---

## 1. Executive Summary

### 1.1 Product Vision
The Smart Traffic Enforcement System is an AI-powered, real-time traffic violation detection platform that automates the identification and documentation of traffic violations including speeding, license plate recognition, and seatbelt non-compliance. The system transforms traditional manual traffic monitoring into an intelligent, scalable, and auditable enforcement solution.

### 1.2 Problem Statement
Current traffic enforcement faces critical challenges:
- **Manual monitoring** is labor-intensive, error-prone, and unscalable
- **Revenue leakage** from undetected violations (estimated 60-70% of violations go unrecorded)
- **Evidence gaps** — lack of photographic/video proof for legal proceedings
- **Inconsistent enforcement** due to human fatigue and bias
- **No centralized analytics** for data-driven policy decisions

### 1.3 Solution Overview
An automated computer vision pipeline that:
1. **Detects and tracks** vehicles in real-time using YOLOv8 + ByteTrack
2. **Recognizes license plates** via specialized LPR model + EasyOCR
3. **Classifies seatbelt usage** through windshield ROI analysis
4. **Estimates vehicle speed** via centroid tracking across calibrated zones
5. **Issues digital challans** with photographic evidence stored in SQLite
6. **Provides operational dashboard** for monitoring, search, and reporting

---

## 2. Target Users & Stakeholders

| User Persona | Role | Primary Needs |
|--------------|------|---------------|
| **Traffic Police Operator** | Field monitoring | Live feed, real-time alerts, violation review |
| **Traffic Control Center** | Central monitoring | Multi-camera view, analytics, trend analysis |
| **Legal/Prosecution Team** | Evidence handling | Tamper-proof records, exportable reports (CSV/PDF) |
| **Transport Authority** | Policy & planning | Violation statistics, hotspot identification, compliance trends |
| **System Administrator** | Deployment & maintenance | Configuration, model updates, health monitoring |

---

## 3. Functional Requirements

### 3.1 Core Detection Capabilities

| FR-ID | Requirement | Priority | Description |
|-------|-------------|----------|-------------|
| FR-01 | Vehicle Detection | **Critical** | Detect cars, motorcycles, buses, trucks using YOLOv8 (COCO classes 2,3,5,7) at ≥30 FPS |
| FR-02 | Multi-Object Tracking | **Critical** | Maintain persistent track IDs across frames using ByteTrack; handle occlusions up to 30 frames |
| FR-03 | License Plate Recognition | **Critical** | Detect plate region → OCR → alphanumeric text; confidence threshold ≥0.60 |
| FR-04 | Seatbelt Classification | **Critical** | Classify driver seatbelt status (Worn/Not Worn/Unknown) from windshield ROI |
| FR-05 | Speed Estimation | **Critical** | Estimate speed in km/h from pixel displacement; calibrated per camera (pixels/meter) |
| FR-06 | Zone-Based Triggering | **High** | Only run LPR/Seatbelt when vehicle centroid enters Detection Zone polygon |
| FR-07 | Violation Logic | **Critical** | Flag violation when vehicle in Violation Zone AND (speed > limit OR seatbelt = Not Worn) |

### 3.2 Evidence & Data Management

| FR-ID | Requirement | Priority | Description |
|-------|-------------|----------|-------------|
| FR-08 | Violation Recording | **Critical** | Auto-generate unique violation ID (format: VIO-YYYYMMDDHHMMSS-XXXXXX) |
| FR-09 | Image Evidence | **Critical** | Save cropped violation snapshot (JPEG, 92% quality) with bounding box context |
| FR-10 | Database Persistence | **Critical** | SQLite with WAL mode for concurrent access; schema per specification |
| FR-11 | Duplicate Prevention | **High** | Per-track challan_issued flag prevents multiple tickets for same violation event |
| FR-12 | Data Export | **High** | CSV and PDF report generation with filtering by date, violation type, plate |

### 3.3 User Interface (Streamlit Dashboard)

| FR-ID | Requirement | Priority | Description |
|-------|-------------|----------|-------------|
| FR-13 | Live Feed Tab | **Critical** | Real-time annotated video with zones, bounding boxes, speed, plate, seatbelt overlay |
| FR-14 | Challan Log Tab | **Critical** | Searchable, sortable, color-coded violation table with pagination (100 rows) |
| FR-15 | Analytics Tab | **High** | Bar charts: violations over time, vehicle type breakdown, speed distribution |
| FR-16 | Sidebar Controls | **Critical** | Source selector (webcam/RTSP/file/upload), Start/Stop, stats cards, export buttons |
| FR-17 | Night Mode Indicator | **Medium** | Visual indicator when low-light enhancement is active |

### 3.4 Input Sources

| FR-ID | Requirement | Priority | Description |
|-------|-------------|----------|-------------|
| FR-18 | Webcam Input | **Critical** | Local USB camera (index 0) |
| FR-19 | RTSP Stream | **Critical** | IP camera streams (authentication in URL) |
| FR-20 | Video File | **Critical** | MP4/AVI/MOV file upload or path |
| FR-21 | Multi-Camera Support | **Medium** | Run multiple app instances on different ports sharing same DB |

---

## 4. Non-Functional Requirements

### 4.1 Performance

| NFR-ID | Metric | Target | Measurement |
|--------|--------|--------|-------------|
| NFR-01 | Inference Latency | < 100ms/frame (CPU), < 30ms/frame (GPU) | End-to-end pipeline |
| NFR-02 | Throughput | ≥ 25 FPS sustained | Worker thread processing rate |
| NFR-03 | Detection Accuracy | Vehicle: ≥95%, LPR: ≥90%, Seatbelt: ≥85% | Validation on test dataset |
| NFR-04 | False Positive Rate | < 5% for violations | Manual audit of 1000+ frames |
| NFR-05 | Queue Depth | ≤ 8 frames | Frame/result queue maxsize |
| NFR-06 | Memory Usage | < 4 GB RAM | Peak during 24h continuous run |

### 4.2 Reliability

| NFR-ID | Requirement | Target |
|--------|-------------|--------|
| NFR-07 | Uptime | 99.9% during operational hours |
| NFR-08 | Auto-Recovery | Restart inference worker on crash within 5s |
| NFR-09 | Data Durability | Zero violation record loss on power failure (WAL + fsync) |
| NFR-10 | Graceful Degradation | Continue vehicle tracking if LPR/Seatbelt models fail |

### 4.3 Scalability

| NFR-ID | Requirement | Target |
|--------|-------------|--------|
| NFR-11 | Camera Count | 1 instance per camera; tested up to 4 concurrent |
| NFR-12 | Database Size | 1M+ violation records without performance degradation |
| NFR-13 | Horizontal Scaling | Add cameras by deploying additional app instances |

### 4.4 Security & Compliance

| NFR-ID | Requirement | Details |
|--------|-------------|---------|
| NFR-14 | Evidence Integrity | SQLite WAL mode; image files immutable after write |
| NFR-15 | Access Control | Dashboard on private network; no public exposure |
| NFR-16 | Audit Trail | All violations timestamped with track_id for traceability |
| NFR-17 | Data Retention | Configurable (default: 7 years per traffic law) |
| NFR-18 | GDPR/Privacy | Face blurring option for public road deployment |

### 4.5 Usability

| NFR-ID | Requirement | Target |
|--------|-------------|--------|
| NFR-19 | Setup Time | < 15 minutes from clone to running dashboard |
| NFR-20 | Calibration | Single config file (settings.py) for all deployment parameters |
| NFR-21 | Model Swapping | Drop .pt files in models/ directory; auto-detected on restart |
| NFR-22 | Logging | Structured JSON logs (loguru) with rotation; ERROR/INFO levels |

---

## 5. User Stories

### Epic 1: Real-Time Violation Detection
- **US-01:** As a Traffic Operator, I want to see live annotated video so I can monitor traffic in real-time
- **US-02:** As a Traffic Operator, I want immediate visual alerts when violations occur so I can respond
- **US-03:** As a System, I want to process frames in a background thread so UI remains responsive

### Epic 2: Evidence Management
- **US-04:** As a Legal Officer, I want each violation to have a unique ID and photo evidence so it's court-admissible
- **US-05:** As a Legal Officer, I want to export violation data as CSV/PDF for case preparation
- **US-06:** As an Admin, I want to search violations by plate, date, or violation type

### Epic 3: Analytics & Reporting
- **US-07:** As a Transport Planner, I want violation trends over time so I can identify problem corridors
- **US-08:** As a Transport Planner, I want vehicle type breakdown so I can target enforcement campaigns
- **US-09:** As a Manager, I want dashboard stats (total, avg speed, seatbelt violations) at a glance

### Epic 4: Deployment & Operations
- **US-10:** As a Field Engineer, I want to calibrate speed estimation by entering two marker positions
- **US-11:** As a Field Engineer, I want to adjust detection zones via normalized coordinates
- **US-12:** As an Admin, I want to swap models without code changes for country-specific plates

---

## 6. System Constraints & Assumptions

### 6.1 Technical Constraints
- **Python 3.10+** runtime required
- **CUDA 12.1** for GPU acceleration (optional but recommended)
- **Models:** yolov8n.pt auto-downloaded; lpr_yolov8.pt and seatbelt_yolov8.pt must be trained/provided
- **EasyOCR** downloads ~300MB language models on first run

### 6.2 Operational Assumptions
- Camera mounted at fixed position with stable view
- Adequate lighting (IR illuminators recommended for night)
- Network bandwidth ≥ 5 Mbps per RTSP stream
- Single lane or multi-lane with consistent perspective

### 6.3 Limitations (Known)
- Seatbelt detection uses heuristic windshield ROI (top 45% of vehicle bbox) — not a trained detector
- Speed estimation assumes planar ground; accuracy degrades on steep gradients
- OCR optimized for Latin-alphabet plates; non-Latin scripts need retraining
- Single-threaded inference worker; multi-GPU not yet supported

---

## 7. Acceptance Criteria

### 7.1 Minimum Viable Product (MVP)
- [ ] Detect vehicles and assign persistent track IDs
- [ ] Estimate speed within ±10% of calibrated ground truth
- [ ] Recognize license plates with ≥85% character accuracy on clear plates
- [ ] Classify seatbelt status with ≥80% accuracy on daytime footage
- [ ] Record violations to SQLite with image evidence
- [ ] Display live feed, challan log, and basic analytics in Streamlit
- [ ] Export CSV and PDF reports
- [ ] Run on webcam, RTSP, and video file inputs

### 7.2 Production Release
- [ ] Night mode (CLAHE + gamma) tested in low-light conditions
- [ ] 24-hour continuous run without memory leaks
- [ ] Multi-camera deployment documented and tested
- [ ] Model retraining pipeline documented for custom plates/seatbelts
- [ ] Audit logging for all database modifications
- [ ] Face blurring option for privacy compliance

---

## 8. Success Metrics (KPIs)

| Metric | Baseline | Target (6 months) | Measurement |
|--------|----------|-------------------|-------------|
| Violations Detected/Day | Manual: ~50 | Automated: ≥200 | DB count |
| Detection Accuracy | N/A | ≥90% (all types) | Audit sample |
| Evidence Completeness | ~40% (manual) | 100% (auto) | Photo per violation |
| Operator Hours Saved | 0 | 8 hrs/day per camera | Time study |
| False Positive Rate | N/A | <5% | Legal review |
| System Uptime | N/A | 99.9% | Monitoring |

---

## 9. Roadmap

| Phase | Timeline | Deliverables |
|-------|----------|--------------|
| **Phase 1: MVP** | Current | Core pipeline, Streamlit dashboard, SQLite, CSV/PDF export |
| **Phase 2: Hardening** | +2 months | Night mode validation, stress testing, audit logs, face blur |
| **Phase 3: Scale** | +4 months | Multi-camera orchestration, REST API, PostgreSQL option |
| **Phase 4: Intelligence** | +6 months | Violation heatmaps, predictive analytics, ANPR watchlist integration |
| **Phase 5: Enterprise** | +9 months | Role-based access, chain-of-custody logs, court integration API |

---

## 10. Appendices

### A. Glossary
| Term | Definition |
|------|------------|
| **Challan** | Official traffic violation notice/ticket |
| **LPR** | License Plate Recognition |
| **ByteTrack** | Multi-object tracking algorithm (association by motion + appearance) |
| **CLAHE** | Contrast Limited Adaptive Histogram Equalization |
| **ROI** | Region of Interest |
| **WAL** | Write-Ahead Logging (SQLite concurrency mode) |

### B. Violation ID Format
```
VIO-YYYYMMDDHHMMSS-XXXXXX
│   │           │      └─ 6-char UUID prefix (uppercase hex)
│   │           └─ Timestamp to second precision
│   └─ Literal prefix
└─ Violation record
Example: VIO-20241215143022-A3B7F1
```

### C. Database Schema
```sql
CREATE TABLE violations (
    violation_id    TEXT PRIMARY KEY,
    vehicle_type    TEXT,
    plate_text      TEXT,
    speed_kmh       REAL,
    seatbelt_status TEXT CHECK(seatbelt_status IN ('Worn','Not Worn','Unknown')),
    image_path      TEXT,
    timestamp       TEXT,
    track_id        INTEGER,
    confidence      REAL
);
```

---

*End of Product Requirements Document*