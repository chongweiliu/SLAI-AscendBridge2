const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const { test } = require('node:test')

const script = fs.readFileSync(path.join(__dirname, '../.claude/workflows/ascend-cannbot-pipeline.js'), 'utf8')
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor
const run = new AsyncFunction('args', 'agent', 'phase', 'log', 'pipeline', script.replace('export const meta', 'const meta'))

const modelId = 'org/model'
const adaptationPath = 'adaptations/org_model'
const operator = 'sample_op'
const commit = 'a'.repeat(40)
const gap = {
  has_gap: true,
  candidates: [{
    op_name: operator,
    gap_type: 'missing',
    decision: 'ascend_c',
    math: 'example operator',
    rationale: 'missing native implementation',
    location: 'adaptation_local',
    torch_npu_native_interface_found: false,
    torch_npu_native_evidence: 'native probes in generation_ready.json',
    torch_npu_composed_implementation_used: false,
    community_search_report: 'operators/sample_op/community_search.json',
    community_search_complete: true,
    existing_community_implementation_found: false,
    community_candidates_reviewed: true,
  }],
}

async function probe(overrides = {}, replay = false) {
  const calls = []
  const integration = {
    success: true,
    e2e_stable: true,
    e2e_calls: 50,
    libraries_loaded: true,
    registrations_verified: true,
    fallback_used: false,
    ops_integrated: [operator],
    acceptance_manifests: ['operators/sample_op/acceptance.json'],
  }
  const okRole = { op_name: operator, success: true }
  const responses = {
    register: { model_id: modelId, adaptation_path: adaptationPath, registered: true },
    'env-check': { env_ok: true, device: 'mock' },
    adapt: { status: 'blocked_by_operator_gap', adaptation_path: adaptationPath, notes: '', blocked_operators: [operator] },
    'operator-gap': gap,
    'cannbot-generation-gate': { success: true, checked_operators: [operator], notes: '' },
    'cannbot-source': {
      success: true,
      checked_operators: [operator],
      snapshot_path: '/mock/.cache/cannbot/snapshots/' + commit,
      commit,
      notes: '',
    },
    ['arch:' + operator]: okRole,
    ['walk:' + operator]: { ...okRole, blocking_issues: 0 },
    ['dev:' + operator]: { ...okRole, tests_pass: true },
    ['rev:' + operator]: {
      ...okRole,
      precision_verified: true,
      pretrained_verified: true,
      sample_count: 50,
      golden_verified: true,
      dtype_cases: ['fp32'],
      shape_cases: ['[8,8]'],
      non_contiguous_verified: true,
      stream_consistency_verified: true,
      repeat_calls: 50,
      metrics: { max_abs_error: 0 },
    },
    integrate: integration,
    'integrate-verify': integration,
    'adapt-resume': {
      status: 'completed',
      adaptation_path: adaptationPath,
      notes: '',
      original_npu_passed: true,
      verified_operators: [operator],
    },
    'adapt-resume-verify': {
      success: true,
      model_id: modelId,
      adaptation_path: adaptationPath,
      checked_operators: [operator],
      notes: '',
    },
    benchmark: { status: 'pending' },
    ...overrides,
  }
  const mockAgent = async (prompt, { label, agentType }) => {
    calls.push({ label, prompt, agentType })
    assert.ok(Object.hasOwn(responses, label), label)
    return responses[label]
  }
  const mockPipeline = (items, ...steps) => Promise.all(items.map(async (item) => {
    let previous = item
    for (const step of steps) previous = await step(previous, item)
    return previous
  }))
  const result = await run({ model_id: modelId, upstream_repo: 'https://example.invalid', replay }, mockAgent, () => {}, () => {}, mockPipeline)
  return {
    result,
    labels: calls.map(({ label }) => label),
    call(label) { return calls.find((call) => call.label === label) },
  }
}

test('hard gap gates CANNBot, then resumes the original adaptation before benchmark', async () => {
  const { result, labels, call } = await probe()
  assert.equal(result.stage, 'Benchmark')
  assert.ok(labels.indexOf('cannbot-generation-gate') < labels.indexOf('cannbot-source'))
  assert.ok(labels.indexOf('integrate') < labels.indexOf('adapt-resume'))
  assert.ok(labels.indexOf('adapt-resume') < labels.indexOf('adapt-resume-verify'))
  assert.ok(labels.indexOf('adapt-resume-verify') < labels.indexOf('benchmark'))
  assert.equal(call('operator-gap').agentType, 'cannbot-adapter')
  const command = "python3 \"$PROJECT_ROOT/scripts/check_operator_generation.py\" --adapt 'adaptations/org_model' --operator 'sample_op' --model-id 'org/model' --stage adaptation"
  assert.ok(call('cannbot-generation-gate').prompt.includes(command))
  assert.equal(call('cannbot-source').agentType, 'cannbot-adapter')
  assert.ok(call('cannbot-source').prompt.includes(command + ' &&\n"$PROJECT_ROOT/scripts/sync_cannbot.sh" --print-path'))
  for (const role of ['arch', 'walk', 'dev', 'rev']) {
    const roleCall = call(role + ':' + operator)
    assert.equal(roleCall.agentType, 'general-purpose')
    assert.ok(roleCall.prompt.includes('/.cache/cannbot/snapshots/' + commit + '/.slai-upstream-version'))
  }
  assert.ok(call('adapt-resume').prompt.includes('list_adaptation_tasks --status in_progress'))
  assert.ok(call('adapt-resume').prompt.includes('--stage adaptation --model-id'))
  assert.ok(call('adapt-resume').prompt.includes('list_adaptation_tasks --status completed'))
  assert.ok(call('adapt-resume-verify').prompt.includes('check_operator_acceptance.py" --adapt \'adaptations/org_model\' --stage adaptation --model-id \'org/model\' --operator \'sample_op\''))
  assert.ok(call('adapt-resume-verify').prompt.includes('list_adaptation_tasks --status completed'))
})

test('failed generation gate prevents CANNBot sync and role startup', async () => {
  const denied = { success: false, checked_operators: [], notes: 'missing reproduction' }
  const { result, labels } = await probe({ 'cannbot-generation-gate': denied })
  assert.equal(result.status, 'operator_preflight_failed')
  assert.equal(labels.at(-1), 'cannbot-generation-gate')
})

test('an incomplete or omitted hard gap cannot be dropped on the way to benchmark', async () => {
  for (const [candidates, expected] of [
    [[], 'operator_gap_unresolved'],
    [[{ ...gap.candidates[0], decision: 'skip' }], 'operator_gap_unresolved'],
    [[{ ...gap.candidates[0], decision: 'search_incomplete' }], 'search_incomplete'],
  ]) {
    const { result, labels } = await probe({ 'operator-gap': { has_gap: true, candidates } })
    assert.equal(result.status, expected)
    assert.equal(labels.at(-1), 'operator-gap')
  }
})

test('native or community reuse bypasses generation and still requires original NPU verification', async () => {
  const reuse = { has_gap: true, candidates: [{ ...gap.candidates[0], decision: 'reuse' }] }
  const success = await probe({ 'operator-gap': reuse })
  assert.equal(success.result.stage, 'Benchmark')
  assert.ok(!success.labels.includes('cannbot-generation-gate'))
  assert.ok(success.labels.includes('adapt-resume'))

  const unverified = await probe({
    'operator-gap': reuse,
    'adapt-resume': { status: 'completed', adaptation_path: adaptationPath, notes: '', dry_run_passed: true },
  })
  assert.equal(unverified.result.status, 'operator_adaptation_unverified')
  assert.equal(unverified.labels.at(-1), 'adapt-resume')
})

test('reported adaptation success still requires independent acceptance and the exact completed board row', async () => {
  for (const verification of [
    { success: false, model_id: modelId, adaptation_path: adaptationPath, checked_operators: [] },
    { success: true, model_id: 'another/model', adaptation_path: adaptationPath, checked_operators: [operator] },
  ]) {
    const { result, labels } = await probe({ 'adapt-resume-verify': verification })
    assert.equal(result.status, 'operator_adaptation_unverified')
    assert.equal(labels.at(-1), 'adapt-resume-verify')
    assert.ok(!labels.includes('benchmark'))
  }
})

test('post-adaptation generation gate uses the optimization scope', async () => {
  const { result, labels, call } = await probe({
    adapt: { status: 'completed', adaptation_path: adaptationPath, notes: '' },
    'operator-gap': { has_gap: true, candidates: [{ ...gap.candidates[0], gap_type: 'performance' }] },
  })
  assert.equal(result.stage, 'Benchmark')
  assert.equal(call('operator-gap').agentType, 'adapter')
  assert.ok(call('cannbot-generation-gate').prompt.includes('--stage optimization'))
  assert.ok(!labels.includes('adapt-resume'))
})

test('replay verifies integrated artifacts and never starts generation', async () => {
  const { result, labels } = await probe({
    adapt: { status: 'completed', adaptation_path: adaptationPath, notes: '' },
  }, true)
  assert.equal(result.stage, 'Benchmark')
  assert.ok(labels.includes('integrate-verify'))
  assert.ok(!labels.includes('cannbot-generation-gate'))
  assert.ok(!labels.includes('cannbot-source'))
  assert.ok(!labels.includes('arch:' + operator))
})
