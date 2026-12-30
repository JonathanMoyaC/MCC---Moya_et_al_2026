"""Equivalent bookkeeping acceleration for the archived Phase 4C model.

All original transition, patient generation, service sampling and queue ranking
functions are retained. Only empty-capacity ranking is skipped, and counters
are computed from the active stage partition instead of rescanning completed
patients each minute. The original model itself is not modified.

Every 1000 steps the original minute recorder and invariant checker also run;
their outputs must be exactly equal to the accelerated recording. For an
exhaustive online comparison set AUDIT_MINUTE_INTERVAL=1.
"""
from collections import Counter
import os
from ueh_mesa.model import EmergencyDepartmentModelMesa, PROCESS_NAMES, SEVERITY_TO_PRIORITY

class EquivalentBookkeepingModel(EmergencyDepartmentModelMesa):
    def _assign_attention(self):
        available = min(self._capacity_at_minute("doctor") - len(self._doctors_busy_until),
                        self._capacity_at_minute("box") - len(self._boxes_busy_until))
        if available <= 0 or not self.queues["attention"]:
            return  # the original sort would select no patient
        return super()._assign_attention()

    def _check_invariants(self):
        occupied = (
            (len(self._active["registration"]), self.config.registration_capacity),
            (len(self._active["triage"]), self.config.triage_capacity),
            (len(self._doctors_busy_until), max(self.config.doctor_capacity_by_hour or (self.config.doctor_capacity,))),
            (len(self._boxes_busy_until), max(self.config.box_capacity_by_hour or (self.config.box_capacity,))),
        )
        if any(used > capacity for used, capacity in occupied):
            raise RuntimeError("resource capacity exceeded")
        active = sum(len(self._active[stage]) + len(self.queues[stage]) for stage in PROCESS_NAMES)
        if len(self.patients) != len(self.patient_results) + active:
            raise RuntimeError("active partition conservation failed")
        interval = int(os.environ.get("AUDIT_MINUTE_INTERVAL", "1000"))
        if self.clock_minute % interval == 0:
            super()._check_invariants()

    def _record_minute(self):
        registration_busy = len(self._active["registration"])
        triage_busy = len(self._active["triage"])
        doctors_busy = len(self._doctors_busy_until)
        boxes_busy = len(self._boxes_busy_until)
        doctor_capacity = self._capacity_at_minute("doctor")
        box_capacity = self._capacity_at_minute("box")
        attention_states = Counter(patient.state for _, patient in self._active["attention"])
        medical_contact = attention_states["medical_contact"]
        evaluation_without_doctor = attention_states["evaluation_without_doctor"]
        post_attention = attention_states["post_attention"]
        if medical_contact + evaluation_without_doctor + post_attention != len(self._active["attention"]):
            raise RuntimeError("unexpected active attention state")
        active = sum(len(self._active[stage]) + len(self.queues[stage]) for stage in PROCESS_NAMES)
        record = {
            "minute": self.clock_minute,
            "queue_registration": len(self.queues["registration"]),
            "queue_triage": len(self.queues["triage"]),
            "queue_attention": len(self.queues["attention"]),
            "active_registration": registration_busy,
            "active_triage": triage_busy,
            "active_attention": len(self._active["attention"]),
            "active_medical_contact": medical_contact,
            "active_evaluation_without_doctor": evaluation_without_doctor,
            "active_post_attention": post_attention,
            "active_patients": active,
            "completed_patients": len(self.patient_results),
            "doctors_busy": doctors_busy,
            "boxes_busy": boxes_busy,
            "doctor_capacity_effective": doctor_capacity,
            "box_capacity_effective": box_capacity,
            "registration_utilization": registration_busy / self.config.registration_capacity,
            "triage_utilization": triage_busy / self.config.triage_capacity,
            "doctor_utilization": doctors_busy / doctor_capacity,
            "box_utilization": boxes_busy / box_capacity,
        }
        interval = int(os.environ.get("AUDIT_MINUTE_INTERVAL", "1000"))
        if self.clock_minute % interval == 0:
            super()._record_minute()
            original = self.minute_results.pop()
            if original != record:
                raise RuntimeError(f"minute bookkeeping differs at minute {self.clock_minute}")
        self.minute_results.append(record)
