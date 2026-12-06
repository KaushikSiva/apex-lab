import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from race_tools.incident_audit import audit


class IncidentAuditTests(unittest.TestCase):
    def test_magic_gzip_and_preincident_latency_without_causal_claim(self):
        rows = [dict(type='meta', track='Zandvoort'),
                dict(type='tick', sim_time_s=1., policy_latency_ms=80., collision=False),
                dict(type='tick', sim_time_s=1.1, policy_latency_ms=5., collision=True)]
        with TemporaryDirectory() as d:
            p = Path(d)/'download.json'
            p.write_bytes(gzip.compress(('\n'.join(json.dumps(r) for r in rows)).encode()))
            report = audit(p, expected_track='Zandvoort')
            collision = report['incidents'][-1]
            self.assertEqual(collision['preceding_late_samples'], 1)
            self.assertFalse(report['causal_diagnosis_established'])
            with self.assertRaises(ValueError):
                audit(p, expected_track='Spa')

    def test_continuous_offtrack_interval_is_not_counted_repeatedly(self):
        rows = [dict(type='meta', track='Spa')]+[
            dict(type='tick', sim_time_s=i*.1, offtrack=True, track_limit_strikes=1) for i in range(4)]
        with TemporaryDirectory() as d:
            p = Path(d)/'replay.json';p.write_text(json.dumps(rows))
            self.assertEqual(len(audit(p)['incidents']), 1)

    def test_stages_with_reset_clocks_do_not_share_incident_windows(self):
        rows = [dict(type='meta', track='Spa'),
            dict(type='tick', stage='Q1', sim_time_s=1., policy_latency_ms=80.),
            dict(type='tick', stage='Race', sim_time_s=1.1, collision=True)]
        with TemporaryDirectory() as d:
            p = Path(d)/'replay.json';p.write_text(json.dumps(rows))
            incident = audit(p)['incidents'][-1]
            self.assertEqual(incident['stage'], 'Race')
            self.assertEqual(incident['preceding_late_samples'], 0)

    def test_aggregate_report_is_not_misreported_as_a_clean_replay(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'judged.json';p.write_text(json.dumps({'findings':[{'kind':'dsq'}]}))
            result = audit(p)
            self.assertFalse(result['sample_evidence_available'])
            self.assertIn('No per-tick', result['missing_evidence_reason'])
