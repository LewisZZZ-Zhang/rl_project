"""Align SB3 CSV dumps with rollout updates, including variable-epoch KL stops."""
import csv
import math


def read_updates(path, completed_steps, rollout_steps=1024, max_epochs=10):
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r.get('train/approx_kl')]
    if completed_steps % rollout_steps or len(rows) != completed_steps // rollout_steps:
        raise ValueError('Missing complete optimizer diagnostics, including final dump')
    previous_counter = 0
    for index, row in enumerate(rows):
        counter = int(row['train/n_updates'])
        if not 1 <= counter - previous_counter <= max_epochs:
            raise ValueError('Repeated or invalid optimizer epoch counter')
        previous_counter = counter
        step = (index + 1) * rollout_steps
        logged_step = row['time/total_timesteps']
        if index == len(rows)-1:
            if logged_step:
                raise ValueError('Expected the callback final dump without a repeated time field')
        elif not logged_step or int(logged_step) != step + rollout_steps:
            raise ValueError('Unexpected delayed optimizer log alignment')
        if not all(math.isfinite(float(row[key])) for key in (
                'train/approx_kl', 'train/clip_fraction', 'train/std')):
            raise ValueError('Non-finite optimizer diagnostic')
        row['optimizer_environment_steps'] = step
    return rows
