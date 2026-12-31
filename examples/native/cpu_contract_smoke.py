#!/usr/bin/env python3
"""Run the two-turn lookup task through HarborRL's native Messages protocol."""
import argparse
import hashlib
import json
import secrets
import tempfile
from pathlib import Path

from harborrl.gateway.messages import ProtocolError, convert
from harborrl.models.qwen import QwenModelAdapter

TASK = Path(__file__).parent / 'tasks' / 'table_lookup'
MODEL = QwenModelAdapter()
TOOL = {'name': 'lookup', 'description': 'Read the named row from the task table.',
        'input_schema': {'type': 'object', 'properties': {'key': {'type': 'string'}},
                         'required': ['key'], 'additionalProperties': False}}


def checksum(value):
    return hashlib.sha256(value.encode()).hexdigest()


def deterministic_policy(request):
    """CPU protocol fixture. Its only observation is the converted model context."""
    message = request['messages'][-1]
    if message['role'] == 'tool':
        return message['content']
    return '<tool_call>{"name":"lookup","arguments":{"key":"target"}}</tool_call>'


def local_policy(checkpoint):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True,
                                                 use_safetensors=True).eval()

    def generate(request):
        ids = MODEL.render_chat(tokenizer, request)
        with torch.inference_mode():
            output = model.generate(torch.tensor([ids]), do_sample=False, max_new_tokens=160)
        generated = output[0, len(ids):].tolist()
        stop_ids = model.generation_config.eos_token_id
        if generated and generated[-1] in (stop_ids if isinstance(stop_ids, list) else [stop_ids]):
            generated.pop()
        return tokenizer.decode(generated, skip_special_tokens=False)

    return generate


def execute(table, call, executions):
    if call['name'] != 'lookup' or call['input'] != {'key': 'target'}:
        raise ProtocolError('lookup accepts only the target row')
    value = json.loads(table.read_text())['target']
    executions.append({'tool_use_id': call['id'], 'name': 'lookup', 'key': 'target',
                       'result_sha256': checksum(value)})
    return {'type': 'tool_result', 'tool_use_id': call['id'], 'content': value}


def verify(table, receipt):
    expected = checksum(json.loads(table.read_text())['target'])
    calls = receipt['executions']
    return int(len(calls) == 1 and calls[0]['tool_use_id'] == receipt.get('requested_id')
               and calls[0]['tool_use_id'] == receipt.get('consumed_id')
               and calls[0]['result_sha256'] == receipt.get('consumed_sha256') == expected
               and receipt.get('answer_sha256') == expected and 'error' not in receipt)


def run(directory, generate, mode):
    table = directory / 'table.json'
    table.write_text(json.dumps({key: secrets.token_hex(12) for key in ('other', 'target')}))
    messages = [{'role': 'user', 'content': (TASK / 'instruction.md').read_text()}]
    receipt = {'policy': mode, 'executions': []}

    def turn():
        request = convert({'model': 'policy', 'max_tokens': 160, 'tools': [TOOL],
                           'messages': messages}, model='policy')
        observation = request['messages'][-1]
        if observation['role'] == 'tool':
            receipt.update(consumed_id=observation['tool_call_id'],
                           consumed_sha256=checksum(observation['content']))
        return MODEL.parse_output(generate(request), response_id=secrets.token_hex(8),
                                  tools=request['tools'])

    try:
        blocks = turn()
        calls = [block for block in blocks if block['type'] == 'tool_use']
        if len(calls) != 1:
            raise ProtocolError('expected one lookup call')
        receipt['requested_id'] = calls[0]['id']
        result = execute(table, calls[0], receipt['executions'])
        messages.extend([{'role': 'assistant', 'content': blocks},
                         {'role': 'user', 'content': [result]}])
        final = turn()
        if len(final) != 1 or final[0]['type'] != 'text':
            raise ProtocolError('expected a final text answer')
        receipt['answer_sha256'] = checksum(final[0]['text'].strip())
    except ProtocolError as exc:
        # Generated tool names/arguments may be private. Record only a stable category.
        receipt['error'] = type(exc).__name__
    receipt['reward'] = verify(table, receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='existing offline Qwen safetensors directory')
    args = parser.parse_args(argv)
    if args.checkpoint and not args.checkpoint.is_dir():
        parser.error('checkpoint must be an existing directory')
    generate = local_policy(args.checkpoint.resolve()) if args.checkpoint else deterministic_policy
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        receipt = run(Path(directory), generate, 'local-qwen' if args.checkpoint else 'deterministic-fixture')
    print(json.dumps(receipt, sort_keys=True))
    return int(receipt['reward'] != 1)


if __name__ == '__main__':
    raise SystemExit(main())
