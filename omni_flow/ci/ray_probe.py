"""Read-only Ray SDK observations; imports finish before the probe handshake."""
from ray._raylet import GcsClientOptions
from ray._private.state import GlobalState


def actor_states(address, groups):
    state = GlobalState()
    try:
        state._initialize_global_state(GcsClientOptions.create(address, None, True, False))
        rows = state.actor_table(None)
        prefixes = tuple(prefix for group in groups
                         for prefix in (f'group_{group}_', f'mm_actor_{group}_'))
        return [dict(actor_id=key, name=value.get('Name', ''), state=value.get('State'),
                     address=value.get('Address', {}).get('IPAddress', ''),
                     death_cause=str(value.get('DeathCause', '')))
                for key, value in rows.items() if str(value.get('Name', '')).startswith(prefixes)]
    finally:
        state.disconnect()
