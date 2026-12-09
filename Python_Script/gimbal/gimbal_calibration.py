#!/usr/bin/env python3
"""Keyboard control and persistent midpoint calibration for two STS3215 servos.

Based on the uploaded keyboard controller (modified from original by Kelvin Chan).
Use M to calibrate both axes, or 1/2 for an individual axis. No EEPROM writes
are made without explicit confirmation. Test on the actual hardware first.
"""
import argparse
import os
import sys
import time

from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts

SERVO_ID_1 = 1
SERVO_ID_2 = 2
BAUDRATE = 115200
DEVICENAME = '/dev/ttyUSB0'
MIN_POS = 0
MAX_POS = 4095
MOVING_SPEED = 500  # slower than original 2400 for workshop calibration
MOVING_ACC = 50
STEP = 40
CENTER = 2048
CENTER_TOLERANCE = 3
POSE_TOLERANCE = 3
CALIBRATION_SETTLE_TIME = 1.0
READ_ATTEMPTS = 3
RETRY_DELAY = 0.3
OFFSET_TOLERANCE = 6

# STS3215 register map (decimal addresses).
ADDR_OFFSET = 31        # two-byte nonvolatile position correction
ADDR_MODE = 33          # 0 = position servo mode
ADDR_TORQUE = 40        # writing 128 invokes firmware midpoint calibration
ADDR_EEPROM_LOCK = 55
CALIBRATE_MIDDLE = 128


class CommunicationError(RuntimeError):
    """Missing or invalid SDK response."""


class ServoFault(RuntimeError):
    """Explicit error reported by a servo."""


class Keyboard:
    """Keep terminal echo disabled during movement, restore for confirmation."""
    def __enter__(self):
        if os.name != 'nt':
            import termios
            import tty
            self.fd = sys.stdin.fileno()
            self.original = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        if os.name != 'nt':
            import termios
            termios.tcsetattr(self.fd, termios.TCSAFLUSH, self.original)

    def confirm(self, prompt):
        if os.name == 'nt':
            return input(prompt)
        import termios
        import tty
        termios.tcsetattr(self.fd, termios.TCSAFLUSH, self.original)
        try:
            return input(prompt)
        finally:
            tty.setcbreak(self.fd, termios.TCSAFLUSH)

    def read(self):
        if os.name == 'nt':
            import msvcrt
            ch = msvcrt.getwch()
            if ch in ('\x00', '\xe0'):
                return {'K': 'left', 'M': 'right', 'H': 'up', 'P': 'down'}.get(
                    msvcrt.getwch(), '')
            return 'escape' if ch == '\x1b' else ch.lower()
        import select
        ch = os.read(self.fd, 1)
        if ch != b'\x1b':
            return ch.decode(errors='ignore').lower() if ch else 'escape'
        seq = b''
        for _ in range(2):
            if not select.select([self.fd], [], [], 0.12)[0]:
                break
            seq += os.read(self.fd, 1)
        return {b'[A': 'up', b'[B': 'down', b'[C': 'right', b'[D': 'left',
                b'OA': 'up', b'OB': 'down', b'OC': 'right', b'OD': 'left'}.get(
                    seq, 'escape' if not seq else '')


def check(packet, servo_id, result, error, action):
    if result != COMM_SUCCESS:
        raise CommunicationError(f'Servo {servo_id}: {action}: {packet.getTxRxResult(result)}')
    if error:
        raise ServoFault(f'Servo {servo_id}: {action}: {packet.getRxPacketError(error)}')


def reconnect(packet):
    """Reopen the existing port object without sending servo commands."""
    port = packet.portHandler
    print('  Reconnecting serial port (no movement commands)...')
    if getattr(port, "is_open", True):
        port.closePort()
    time.sleep(RETRY_DELAY)
    if not port.setBaudRate(packet.calibration_baudrate):
        raise CommunicationError('Could not reopen serial port at configured baud rate')
    # A failed SDK transaction can leave this software flag set.
    if hasattr(port, 'is_using'):
        port.is_using = False
    time.sleep(RETRY_DELAY)


def retry_read(packet, action):
    """Retry only communication/transport failures, not explicit servo faults."""
    last = None
    for attempt in range(1, READ_ATTEMPTS + 1):
        try:
            if attempt == READ_ATTEMPTS:
                reconnect(packet)
            return action()
        except (CommunicationError, OSError) as exc:
            last = exc
            print(f'  Read attempt {attempt}/{READ_ATTEMPTS}: {exc}')
            if attempt < READ_ATTEMPTS:
                time.sleep(RETRY_DELAY)
    raise CommunicationError(f'Readback failed after {READ_ATTEMPTS} attempts: {last}') from last


def read_position(packet, servo_id):
    def read():
        pos, result, error = packet.ReadPos(servo_id)
        check(packet, servo_id, result, error, 'read position')
        return pos
    pos = retry_read(packet, read)
    if not MIN_POS <= pos <= MAX_POS:
        raise RuntimeError(f'Servo {servo_id}: position {pos} outside single-turn range')
    return pos


def read_register(packet, servo_id, address, size=1):
    read = packet.read1ByteTxRx if size == 1 else packet.read2ByteTxRx
    def attempt():
        value, result, error = read(servo_id, address)
        check(packet, servo_id, result, error, f'read register {address}')
        return value
    return retry_read(packet, attempt)


def write_register(packet, servo_id, address, value):
    result, error = packet.write1ByteTxRx(servo_id, address, value)
    check(packet, servo_id, result, error, f'write register {address} = {value}')


def stationary_position(packet, servo_id, timeout=3.0):
    """Require stopped servo and stable actual encoder readings."""
    deadline = time.monotonic() + timeout
    previous = None
    while time.monotonic() < deadline:
        pos = read_position(packet, servo_id)
        def read_moving():
            moving, result, error = packet.ReadMoving(servo_id)
            check(packet, servo_id, result, error, 'read moving flag')
            return moving
        moving = retry_read(packet, read_moving)
        if not moving and previous is not None and abs(pos - previous) <= POSE_TOLERANCE:
            return pos
        previous = pos if not moving else None
        time.sleep(0.1)
    raise RuntimeError(f'Servo {servo_id}: not stationary; calibration aborted')


def decode_offset(raw):
    # STS offset is sign-magnitude, direction at bit 11.
    return -(raw & 0x7ff) if raw & 0x800 else raw & 0x7ff


def set_lock(packet, servo_id, desired):
    """A lock/unlock write is idempotent; verify before any repeat."""
    for attempt in range(1, READ_ATTEMPTS + 1):
        try:
            write_register(packet, servo_id, ADDR_EEPROM_LOCK, desired)
        except (CommunicationError, OSError) as exc:
            print(f'  Servo {servo_id}: lock write acknowledgement uncertain: {exc}')
        time.sleep(0.1)
        if read_register(packet, servo_id, ADDR_EEPROM_LOCK) == desired:
            return
        if attempt < READ_ATTEMPTS:
            time.sleep(RETRY_DELAY)
    raise RuntimeError(f'Servo {servo_id}: EEPROM lock state {desired} not verified')


def offset_error(old_raw, new_raw, before, after):
    # The sign-magnitude offset can wrap across the single-turn boundary.
    difference = decode_offset(new_raw) - decode_offset(old_raw) - (before - after)
    return abs((difference + 2048) % 4096 - 2048)


def calibrate_middle(packet, servo_id, expected_position):
    """One midpoint write at most; verify even after a missing acknowledgement."""
    if read_register(packet, servo_id, ADDR_MODE) != 0:
        raise RuntimeError(f'Servo {servo_id}: not in position mode')
    old_offset = read_register(packet, servo_id, ADDR_OFFSET, 2)
    before = stationary_position(packet, servo_id)
    if abs(before - expected_position) > POSE_TOLERANCE:
        raise RuntimeError(f'Servo {servo_id}: pose changed since confirmation; not calibrated')
    uncertain = False
    try:
        set_lock(packet, servo_id, 0)
        pre_write = stationary_position(packet, servo_id)
        if abs(pre_write - before) > POSE_TOLERANCE:
            raise RuntimeError(f'Servo {servo_id}: pose changed while unlocking')
        try:
            write_register(packet, servo_id, ADDR_TORQUE, CALIBRATE_MIDDLE)
        except (CommunicationError, OSError) as exc:
            uncertain = True
            print(f'  Servo {servo_id}: calibration acknowledgement uncertain: {exc}')
            print('  Waiting for firmware; will verify instead of repeating the command.')
        finally:
            # Even on an invalid reply or explicit fault, let firmware settle.
            time.sleep(CALIBRATION_SETTLE_TIME)
    finally:
        try:
            set_lock(packet, servo_id, 1)
        except (RuntimeError, OSError, KeyboardInterrupt) as exc:
            print(f'  WARNING: Servo {servo_id} EEPROM lock could not be verified: {exc}')
            raise
    new_offset = read_register(packet, servo_id, ADDR_OFFSET, 2)
    after = stationary_position(packet, servo_id)
    print(f'  Servo {servo_id}: position {before} -> {after}; '
          f'offset {decode_offset(old_offset)} -> {decode_offset(new_offset)} '
          f'(raw 0x{old_offset:04x} -> 0x{new_offset:04x})')
    if abs(after - CENTER) > CENTER_TOLERANCE:
        raise RuntimeError(f'Servo {servo_id}: midpoint {after} not near {CENTER}; do not retry blindly')
    if uncertain and offset_error(old_offset, new_offset, pre_write, after) > OFFSET_TOLERANCE:
        raise RuntimeError(f'Servo {servo_id}: offset change inconsistent with encoder change')
    if uncertain and new_offset == old_offset:
        raise RuntimeError(f'Servo {servo_id}: acknowledgement lost and offset unchanged; write not verified')
    if uncertain:
        print(f'  Servo {servo_id}: recovered; midpoint, offset and lock verified despite bad reply.')
    return after


def confirm_calibration(packet, ids, keyboard):
    # Preflight all selected axes before modifying any servo.
    before = {}
    for servo_id in ids:
        if read_register(packet, servo_id, ADDR_MODE) != 0:
            raise RuntimeError(f'Servo {servo_id}: not in position mode')
        before[servo_id] = stationary_position(packet, servo_id)
        offset = read_register(packet, servo_id, ADDR_OFFSET, 2)
        print(f'  Servo {servo_id}: position {before[servo_id]}, '
              f'existing offset {decode_offset(offset)} (raw 0x{offset:04x})')
    print('This changes persistent servo offsets, not just Python variables.')
    print('Support the camera/tilt axis, keep hands clear of moving parts, and keep power stable.')
    print('The firmware may change torque state. Do not move the gimbal during calibration.')
    if keyboard.confirm('Type YES to set the selected positions as the new midpoint: ').strip() != 'YES':
        print('Calibration cancelled. No registers changed.')
        return False
    completed = []
    try:
        for servo_id in ids:
            calibrate_middle(packet, servo_id, before[servo_id])
            completed.append(servo_id)
        # Confirm the final pose of every selected axis after all writes.
        for servo_id in ids:
            pos = stationary_position(packet, servo_id)
            if abs(pos - CENTER) > CENTER_TOLERANCE:
                raise RuntimeError(f'Servo {servo_id}: final midpoint check failed ({pos})')
    except (RuntimeError, OSError, KeyboardInterrupt) as exc:
        print(f'Calibration interrupted/failed: {exc}')
        print(f'Individually verified axes: {completed}. Other writes may also have taken effect.')
        print('Do not start the tracker. Inspect the gimbal and read back both servos first.')
        raise RuntimeError('Calibration not fully verified') from exc
    print('Calibration readback OK. Power-cycle safely and check positions with P to verify persistence.')
    print('No automatic movement was commanded by this program after calibration.')
    return True


def show_positions(packet):
    positions = {i: read_position(packet, i) for i in (SERVO_ID_1, SERVO_ID_2)}
    print(f'Yaw (ID 1): {positions[1]:4d}  |  Pitch (ID 2): {positions[2]:4d}')
    return positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default=DEVICENAME)
    parser.add_argument('--baudrate', type=int, default=BAUDRATE)
    parser.add_argument('--step', type=int, default=STEP)
    parser.add_argument('--yaw-min', type=int, default=MIN_POS)
    parser.add_argument('--yaw-max', type=int, default=MAX_POS)
    parser.add_argument('--pitch-min', type=int, default=MIN_POS)
    parser.add_argument('--pitch-max', type=int, default=MAX_POS)
    args = parser.parse_args()
    limits = {1: (args.yaw_min, args.yaw_max), 2: (args.pitch_min, args.pitch_max)}
    if not 1 <= args.step <= 4095 or any(not 0 <= lo <= hi <= 4095 for lo, hi in limits.values()):
        parser.error('Use step 1..4095 and ordered axis limits within 0..4095')
    if not sys.stdin.isatty():
        parser.error('Run from an interactive terminal')
    port = PortHandler(args.port)
    packet = sms_sts(port)
    packet.calibration_baudrate = args.baudrate
    try:
        if not port.openPort():
            raise RuntimeError('Failed to open serial port')
        if not port.setBaudRate(args.baudrate):
            raise RuntimeError('Failed to set baudrate')
        for servo_id in limits:
            if read_register(packet, servo_id, ADDR_MODE) != 0:
                raise RuntimeError(f'Servo {servo_id}: not in position mode')
        print('Keyboard control: arrows = move, P = positions, M = calibrate both,')
        print('1/2 = calibrate one axis, Q/Esc = quit. Use safe mechanical limits.')
        with Keyboard() as keyboard:
            show_positions(packet)
            while True:
                key = keyboard.read()
                if key in ('q', 'escape'):
                    break
                if key == 'p':
                    show_positions(packet)
                elif key in ('m', '1', '2'):
                    ids = (1, 2) if key == 'm' else (int(key),)
                    if confirm_calibration(packet, ids, keyboard):
                        # End session: avoid sending commands in the old coordinate system.
                        show_positions(packet)
                        print('Calibration saved; exiting. Restart to make further adjustments.')
                        break
                elif key in ('left', 'right', 'up', 'down'):
                    servo_id = 1 if key in ('left', 'right') else 2
                    direction = 1 if key in ('right', 'up') else -1
                    current = stationary_position(packet, servo_id)
                    lo, hi = limits[servo_id]
                    if not lo <= current <= hi:
                        raise RuntimeError(f'Servo {servo_id}: current pose outside configured limits')
                    target = max(lo, min(hi, current + direction * args.step))
                    if target != current:
                        result, error = packet.WritePosEx(servo_id, target, MOVING_SPEED, MOVING_ACC)
                        check(packet, servo_id, result, error, 'move')
                        stationary_position(packet, servo_id)
                    show_positions(packet)
        return 0
    except (RuntimeError, OSError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('\nInterrupted.')
        return 130
    finally:
        try:
            port.closePort()
        except (OSError, AttributeError) as exc:
            print(f'Serial port close warning: {exc}')
        else:
            print('Serial port closed.')


if __name__ == '__main__':
    sys.exit(main())
