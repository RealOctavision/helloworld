import datetime
print('STATUS_KST:', datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).strftime('%Y-%m-%d %H:%M:%S'))
print('GPU:', torch.cuda.get_device_name(0))
for label, state_path in [('transfer', queue_state), ('students/generalization', remaining_state), ('scale confirmation', scale_state), ('adaptive follow-up', adaptive_state), ('student follow-up', student_followup_state)]:
    state = json.loads(state_path.read_text())
    print('QUEUE:', label, state)
    if state['status'] == 'running':
        process_path = pathlib.Path('/proc') / str(state['pid'])
        command = (process_path / 'cmdline').read_bytes().replace(b'\x00', b' ').decode()
        process_state = (process_path / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        assert state['script'] in command and process_state != 'Z'
        print('VERIFIED_LIVE_PROCESS:', state['pid'], process_state, state['script'])
teacher_choice_path = loop_root / 'expanded/student_teacher_selection.json'
if teacher_choice_path.exists():
    choice = json.loads(teacher_choice_path.read_text())
    for row in choice['candidates']:
        print('TEACHER_CONFIRMED_3SEEDS:', row['config']['name'], 'February macro-F1', round(100*row['mean'],2), 'SD', round(100*row['sd'],2))
    print('SELECTED_TEACHER:', choice['selected']['config']['name'])
progress_path = loop_root / 'expanded/progress.json'
adaptive_stage = json.loads(adaptive_state.read_text()).get('stage')
if adaptive_stage == 'temporal_sampling':
    progress_path = loop_root / 'temporal_sampling/temporal_sampling_progress.json'
elif adaptive_stage == 'longer_pretraining':
    progress_path = loop_root / 'expanded/pretrain_followup_progress.json'
if json.loads(student_followup_state.read_text())['status'] == 'running':
    progress_path = loop_root / 'expanded/student_followup_progress.json'
if not progress_path.exists():
    progress_path = loop_root / 'expanded/progress.json'
progress = json.loads(progress_path.read_text())
current = progress.get('current', {})
print('CURRENT:', progress.get('stage', progress.get('status')), current.get('name', current), 'labels/class:', current.get('budget'), 'seed:', current.get('seed'))
for row in json.loads((loop_root / 'expanded/scale_summary.json').read_text())['rows']:
    print('DATA_SCALE seed42:', row['config']['budget'], 'labels/class, February macro-F1', round(100*row['val']['macro_f1'],2))
transfer_path = loop_root / 'expanded/transfer_screen.json'
if transfer_path.exists():
    for row in json.loads(transfer_path.read_text())['rows']:
        print('PRETRAIN_TRANSFER seed42:', row['pretraining']['objective'], row['pretraining']['init'], row['config']['budget'], 'labels/class, February macro-F1', round(100*row['val']['macro_f1'],2), 'LR', row['config']['lr'])
for name in ['student_summary.json', 'generalization_summary.json', 'scale_confirmation_summary.json']:
    path = loop_root / 'expanded' / name
    if path.exists():
        report = json.loads(path.read_text())
        print('STAGE_REPORT:', name, report['status'], report.get('means', report.get('confirmed', '')))
print('NUMERICAL_FAILURE: original masked/public1000 trial preserved; separate LR0.0003 recovery + matched public control.')
for label, handle in [('transfer', recovery_process), ('remaining', remaining_process), ('scale', scale_process), ('adaptive', adaptive_process), ('student follow-up', student_followup_process)]:
    if handle is not None:
        print('ACTUAL_HANDLE:', label, handle.pid, 'exit', handle.poll())
