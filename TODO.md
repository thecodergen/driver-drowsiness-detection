# TODO - AI Driver Drowsiness Detection

## Plan (approved)
### Goals
Improve runtime detection reliability by updating:
- `main.py`: alarm event gating, blink stability, head-pose consistency, GUI/thread stability fixes
- `utils/face_utils.py`: head pose projection/vector direction accuracy
- `utils/alarm.py` (minor): robust siren stop synchronization if needed

### Steps
1. Implement sleep/yawn/distraction **event-based gating** and transition logging to prevent repeated alarms/spam.
2. Add **blink stability** (hysteresis + blink cooldown) to avoid double counting from noisy EAR fluctuations.
3. Fix/verify `main.py` GUI widget updates (ensure correct label refs exist and don’t crash).
4. Replace the head direction vector drawing with a **projection-based** approach using the rotation matrix.
5. Run a quick static sanity check by importing key modules / executing `python -m py_compile`.
6. (Optional) Make minimal adjustments in `utils/alarm.py` only if siren stop logic is found unreliable.

## Progress
- Completed: 1, 2, 3, 4, 5 (compile/import sanity checks).


