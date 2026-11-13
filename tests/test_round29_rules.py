"""Round 29 rule: transfer_source (a bank transfer pays from an account banking.get_balance showed). Invented data."""
from lifemate.agent.rules import Rules
from lifemate.io.catalog import ASK_TOOL, Catalog


def _tool(name, kind, required=()):
    return {"name": name, "kind": kind, "description": "", "returns": "",
            "parameters": {"type": "object", "required": list(required),
                           "properties": {k: {"type": "string"} for k in required}}}


CAT = Catalog({"apps": [
    {"id": "banking", "name_vi": "Ngân hàng", "tools": [
        _tool("banking.get_balance", "read"), _tool("banking.list_beneficiaries", "read"),
        _tool("banking.transfer", "write", ["from_account_id", "beneficiary_id", "amount"])]},
    {"id": "ewallet", "name_vi": "Ví", "tools": [_tool("ewallet.get_balance", "read"),
                                                 _tool("ewallet.transfer", "write", ["contact_id", "amount"])]},
]})
NOW = {"current_time": "2026-03-02T09:00:00+07:00"}
BALANCE = {"name": "banking.get_balance", "arguments": {}}
ACCOUNTS = {"ok": True, "accounts": [{"id": "tk_71", "name": "Tài khoản lương", "balance": 9000000},
                                     {"id": "tk_72", "name": "Tài khoản tích luỹ", "balance": 40000000}]}
PAYEES = {"ok": True, "beneficiaries": [{"id": "nh_15", "name": "Cô Tư bán vải"}, {"id": "nh_16", "name": "Chú Bảy xe ôm"}]}
TEXT = "Chuyển cho cô Tư bán vải hai triệu tiền hàng nha."
ON = ["transfer_source"]


def _sample(history=()):
    return {"id": "x", "context": NOW, "history": list(history)}


def _transfer(source):
    return {"name": "banking.transfer", "arguments": {"from_account_id": source, "beneficiary_id": "nh_15", "amount": 2000000}}


def _balance_turn(result=ACCOUNTS, with_result=True):
    turn = {"role": "assistant", "text": "Dạ.", "tool_calls": [BALANCE]}
    if with_result:
        turn["tool_results"] = [result]
    return [{"role": "user", "text": "Tài khoản tôi còn bao nhiêu?"}, turn]


def test_transfer_source_reads_the_accounts_then_turns_down_once():
    r = Rules(CAT, _sample(), TEXT, ON)
    r.record({"name": "ewallet.get_balance", "arguments": {}}, {"ok": True, "balance": 700000})
    r.record({"name": "banking.list_beneficiaries", "arguments": {}}, PAYEES)
    act = r.before(_transfer("nh_16"))  # a beneficiary's ID as the source, no account read
    assert act.rule == "transfer_source" and act.kind == "insert" and act.call == BALANCE
    r.record(BALANCE, ACCOUNTS)
    act = r.before(_transfer("nh_16"))
    assert act.kind == "block" and "tk_71" in act.feedback and "tk_72" in act.feedback
    assert r.before(_transfer("nh_16")) is None  # told once: the rule never picks the account itself
    assert r.fired == ["transfer_source", "transfer_source"]


def test_transfer_source_leaves_a_shown_account():
    r = Rules(CAT, _sample(), TEXT, ON)
    r.record(BALANCE, ACCOUNTS)
    assert r.before(_transfer("tk_71")) is None and r.before(_transfer("tk_72")) is None
    # accounts shown in the history count; an ID that is none of them is turned down without a new read
    r = Rules(CAT, _sample(_balance_turn()), TEXT, ON)
    assert r.before(_transfer("tk_72")) is None
    assert r.before(_transfer("tk_73")).kind == "block"


def test_transfer_source_near_misses():
    # an account-shaped ID with no read at all: gold always reads first, so the read is added, then the call runs
    r = Rules(CAT, _sample(), TEXT, ON)
    assert r.before(_transfer("tk_71")).kind == "insert"
    r.record(BALANCE, ACCOUNTS)
    assert r.before(_transfer("tk_71")) is None
    # a read that showed no account (this turn or a history turn without results): nothing to check against
    r = Rules(CAT, _sample(), TEXT, ON)
    r.record(BALANCE, {"ok": True, "accounts": []})
    assert r.before(_transfer("nh_16")) is None
    assert Rules(CAT, _sample(_balance_turn(with_result=False)), TEXT, ON).before(_transfer("nh_16")) is None
    # other tools, an ask for the transfer, and the rule switched off
    r = Rules(CAT, _sample(), TEXT, ON)
    assert r.before({"name": "ewallet.transfer", "arguments": {"contact_id": "nh_16", "amount": 5}}) is None
    assert r.before({"name": ASK_TOOL, "arguments": {"tool_name": "banking.transfer", "params": ["amount"]}}) is None
    assert Rules(CAT, _sample(), TEXT, []).before(_transfer("nh_16")) is None
    # a catalog without the balance read
    small = Catalog({"apps": [{"id": "banking", "name_vi": "Ngân hàng", "tools": [
        _tool("banking.transfer", "write", ["from_account_id", "beneficiary_id", "amount"])]}]})
    assert Rules(small, _sample(), TEXT, ON).before(_transfer("nh_16")) is None
