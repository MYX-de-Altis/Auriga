import assert from 'node:assert/strict';
import test from 'node:test';
import { environmentLabel } from './task-labels.js';

// The library row's environment label from the identifiers each environment's runs record: RoboCasa runs record
// data_origin robocasa_runtime, backend robocasa_mujoco and runtime_protocol robocasa-native-v1; a record naming
// RoboColiseum is labelled so even when another field names RoboDojo.
test('environment labels name each environment from its recorded identifiers', () => {
  for (const [record, label] of [
    [{ manifest: { data_origin: 'robocasa_runtime', runtime_protocol: 'robocasa-native-v1', capabilities: { backend: 'robocasa_mujoco' } } }, 'RoboCasa 仿真环境'],
    [{ summary: { runtime_protocol: 'robocasa-native-v1' } }, 'RoboCasa 仿真环境'],
    [{ manifest: { data_origin: 'geniesim_corobot', runtime_protocol: 'robocoliseum-corobot-request-v1' } }, 'RoboColiseum 仿真环境'],
    [{ summary: { environment: 'robocoliseum', runtime_protocol: 'robodojo-native-v1' } }, 'RoboColiseum 仿真环境'],
    [{ manifest: { data_origin: 'robodojo_runtime', runtime_protocol: 'robodojo-native-v1' } }, 'RoboDojo 仿真环境'],
    [{ data_origin: 'synthetic_fixture' }, '合成测试环境'],
    [{ data_origin: 'other_runtime' }, 'other_runtime'],
    [{}, '环境未注明'],
  ]) assert.equal(environmentLabel(record), label, JSON.stringify(record));
});
