# CareLoop Sample Medical Documents

These sample raw documents demonstrate how CareLoop converts unstructured hospital discharge notes, prescriptions, and lab reports into structured daily recovery actions and safety checks.

---

## Sample 1: Urgent Walk-In Clinic Prescription (Conflict Demo)

```text
CITY CARE WALK-IN CLINIC — OUTPATIENT PRESCRIPTION
Patient: Ramesh Kulkarni (Age 64, M)
Date: 2026-12-08
Chief Complaint: Mild throat irritation and cough x 2 days

Rx:
1. Tab Augmentin 625 mg (Amoxicillin-Clavulanate) — 1 tab BD x 5 days after meals
2. Tab Paracetamol 500 mg — 1 tab SOS for fever/body ache (max 3/day)
3. Warm saline gargles TID

Note: Patient did not carry hospital discharge file to walk-in visit.
```

---

## Sample 2: Pathology Lab Report Upload (Closes Missing Lab Gap)

```text
SAHYADRI DIAGNOSTICS — BIOCHEMISTRY & HEMATOLOGY REPORT
Patient: Ramesh Kulkarni | Age/Sex: 64Y / Male | Ref: Dr. A. Gokhale (Cardiology)
Sample Collected: 2026-12-08 08:15 IST

Test Results:
- HbA1c (HPLC): 7.9 % (Target for known T2DM: <7.0%)
- Fasting Blood Glucose: 148 mg/dL (Ref: 70–100 mg/dL)
- Serum Creatinine: 1.12 mg/dL (Ref: 0.70–1.30 mg/dL)
- Serum Potassium (K+): 4.4 mEq/L (Ref: 3.5–5.1 mEq/L)
- Hemoglobin: 12.8 g/dL (Ref: 13.0–17.0 g/dL)

Lab Comment: Mildly elevated HbA1c and fasting glucose; renal function and electrolytes stable. Share with cardiology/medicine clinic at next follow-up.
```

---

## Sample 3: Fragmented Hospital Discharge Summary (Post-Surgery Demo)

```text
APEX HOSPITAL — DISCHARGE SUMMARY
Patient: Meera Joshi | Age: 49 | Sex: Female
Admission: 2026-12-04 | Discharge: 2026-12-07
Diagnosis: Status post Laparoscopic Cholecystectomy (uncomplicated)
Known Allergies: Sulfa drugs (rash)

Discharge Medications:
1. Tab Pantoprazole 40 mg — 1 tab OD before breakfast x 14 days
2. Tab Paracetamol 650 mg — 1 tab TDS after food x 5 days
3. Tab Cefixime 200 mg — 1 tab BD after food x 5 days
4. Syp Lactulose 15 ml — HS if constipated

Diet & Activity:
- Soft, low-fat diet for 2 weeks; avoid fried/oily meals.
- Keep surgical dressings clean and dry; gentle walking allowed; no lifting >3 kg for 3 weeks.

Follow-up & Labs:
- Surgical OPD wound & suture check in 5 days (2026-12-12) — please book slot.
- Liver function test (LFT) blood test before review.

Warning Signs (Return to Hospital / Emergency):
- High fever (>100.4 F), worsening abdominal pain, yellow eyes, persistent vomiting, or redness/pus at incision site.
```
