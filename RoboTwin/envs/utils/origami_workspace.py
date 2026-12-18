from contextvars import ContextVar


active_task = ContextVar('origami_workspace', default=None)


def translate(bounds, lower, upper):
    if lower <= bounds[0] and bounds[1] <= upper:
        return bounds
    width = min(bounds[1] - bounds[0], upper - lower)
    start = max(lower, min(bounds[0], upper - width))
    return start, start + width


def workspace_limits(xlim, ylim):
    """Map far-edge sampling windows into Origami V2's comfortable reach envelope.

    Uses an explicit whitelist of tasks that benefit from workspace alignment so
    already-high-pass tasks keep their original RoboTwin sampling distributions.
    Non-Origami embodiments leave active_task as None and are returned untouched.
    """
    task = active_task.get()
    if task is None:
        return xlim, ylim
    if task == 'move_can_pot':
        if ylim[0] > 0:
            return (-0.31, 0.31), (0.015, 0.08)
        return xlim, (-0.095, -0.045)
    if task in ('pick_dual_bottles', 'pick_diverse_bottles'):
        return ((-0.22, -0.08) if xlim[0] < 0 else (0.08, 0.22)), (0.022, 0.08)
    if task == 'move_pillbottle_pad_enhanced' and ylim[1] > 0.08:
        return xlim, (ylim[0], 0.08)
    if task == 'put_object_cabinet':
        if ylim[0] > 0:
            return xlim, (0.115, 0.165)
        return (-0.28, 0.28), (-0.125, -0.065)
    if task == 'hanging_mug':
        if ylim[0] > 0:
            return (0.145, 0.215), (-0.065, 0.005)
        return (-0.21, -0.105), (-0.09, -0.01)
    if task == 'put_bottles_dustbin':
        return (-0.19, 0.19), (-0.105, -0.015)
    if task == 'grab_roller':
        return (-0.13, 0.13), (-0.12, -0.05)
    if task == 'move_playingcard_away':
        return (-0.15, 0.15), (-0.1, 0.055)
    if task in ('place_dual_shoes', 'place_shoe', 'open_laptop'):
        return xlim, (-0.09, 0.05)
    if task == 'place_fan':
        return xlim, (-0.12, -0.04)
    if task in ('stack_bowls_two', 'stack_bowls_three'):
        return (-0.27, 0.27), (-0.11, 0.07)
    if task == 'place_object_basket' and xlim[0] == xlim[1]:
        return (xlim[0] - 0.025, xlim[0] + 0.025), (-0.11, -0.05)
    if task in ('place_object_stand', 'click_bell', 'scan_object', 'turn_switch'):
        return translate(xlim, -0.34, 0.34), translate(ylim, -0.23, 0.07)
    return xlim, ylim
