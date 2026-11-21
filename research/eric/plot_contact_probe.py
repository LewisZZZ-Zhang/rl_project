"""Plot a completed fixture probe without treating depth as robot success."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
data = json.loads((root / 'result.json').read_text())
assert data['status'] == 'completed'
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for case in data['cases']:
    trace = case['trace']
    ts = [x['step'] * .004 for x in trace]
    axes[0].plot(ts, [x['local_insert_frame_m'][2] * 1000 for x in trace], label=case['case'])
    axes[1].plot(ts, [x['angle_error_deg'] for x in trace], label=case['case'])
axes[0].plot(ts, [x['target_frame_z_m'] * 1000 for x in trace], 'k--', label='commanded target')
axes[0].set(ylabel='Insertion reference height above socket origin (mm)', xlabel='Time (s)')
axes[1].set(ylabel='Orientation tracking error (degrees)', xlabel='Time (s)')
axes[0].legend(fontsize=7)
for ax in axes:
    ax.grid(alpha=.2)
fig.suptitle('RoboDojo insertion: compliant fixture diagnostic (not learned robot control)')
fig.tight_layout()
fig.savefig(root / 'contact_curves.png', dpi=140)
