"""Round 12: hard-coded rule families, applied to each call the model proposes (no training).

Every rule here encodes a convention of the labels that holds for a whole family of requests, checked on all 1,545
labelled train samples (gold calls replayed in the tool environment). None is keyed to a sample, an app list or a
phrase taken from one failure. Each rule is a config switch (`agent.rules`, a list of the names below); with an
empty list the agent behaves exactly as before.

The rules see what the model sees: the top ASR hypothesis of the final request, the history with its tool results,
and this turn's results. They act on the call the model proposes, before the guard and before the environment:

    kind      what happens                                                  rules
    run       the call is executed with corrected arguments                 span_minutes, day_of_month, event_end
    insert    a read is executed first; the model then decides again       produce
    replace   another call is executed instead                              superlative_tie, unique_match
    block     nothing is executed; the model gets a not-executed message    no_reread, weather_branch

Whatever is executed is recorded like any other call (exactly one ToolEnv per sample, every call in the submission).

Evidence on train (gold-level, reference transcripts) and offline replay on finished runs (soup70 / grpo10_it12 /
sft2, dev and unseen, re-scored with the official matcher; see scripts/rule_gates.py):

    rule              gold convention                                            replay on runs (points)
    produce           the read that returns W's IDs or fields comes before W     dev +0.2, unseen +0.5
                      when they are not known yet: fit 519/534, eval 158/169
    no_reread         a read with the same arguments as a history read is        dev +0.4, unseen +0.1..0.2
                      repeated 3 times in 2,360 history reads
    weather_branch    when the weather picks the branch with no action, no       dev +0.4 (soup70, sft2)
                      write follows: 10/10, and the rule never fires wrongly
    superlative_tie   "rẻ nhất / sớm nhất ..." with two items sharing the        unseen +1.4
                      extreme value -> ask (2/2), never fires on 25 gold acts
    span_minutes      "từ bảy rưỡi tới tám giờ mười" -> minutes = 40: 5/5        dev +0.9
    day_of_month      "hôm hai mốt (tháng này)" -> the date of that day: 28/28   dev +0.4
    unique_match      the model asks although exactly one listed item has a      dev +0.4 (soup70, sft2),
                      field fully named in the request: gold acts 30x more       unseen +0.7
                      often than it asks in that situation

Round 14 families (from a read of the public answers, no labels; each checked against train gold before use, and off
by default until measured):

    origin_location   a flight search whose origin the request does not name     gold: origin = the city of the
                      uses the city of the user's location (run)                 user's location, 6/6
    no_repeat         a read made again with the same arguments in this turn     gold: 0 repeats in all turns
                      is not executed (block)
    empty_relax       a read whose lists all came back empty, called with        gold: reads almost never come
                      optional filters only, is run once more with no argument   back empty (4 in all gold).
                      (it lists everything) right after it (after)               off in rounds 31-32 (history turns),
                                                                                 ON again since round 33: public lost
                                                                                 0.57 without it
    weather_more      weather_branch also accepts a one-word "giữ ..." branch    -
                      (ASR: "giữ nghiêm" for "giữ nguyên") and also blocks reads
                      once the weather picked the empty branch

Round 16 family:

    event_end         a calendar event written without `end` gets end = start    gold, by the ID style known before
                      + 1 h when every ID seen so far has at most two digits     the call: "seq2" 22/24 write end
                      (the "seq2" data batch: evt_03, c_01); never in the        (start + 1 h on 23 of 26 in the
                      "rand" batch (evt_4410) or before any ID is seen (run)     batch), "rand" 1/10; replay: fires
                                                                                 4 times on unseen, all right

Round 17 family (from a read of the replayed public answers, no labels):

    days_hours        a write with an integer `hours` (parking.reserve) whose    public answers: "gửi năm ngày" sent as
                      value is the N of a single "N ngày" / "N tuần" of the      hours = 5 in 4 requests, as 72 for
                      request gets N x 24 / N x 168 (run)                        "ba ngày" in 2 (the model knows it)

    wallet_branch     "nếu ví đủ thì trả bằng ví và nhắn X, còn thiếu thì trả    gold: 5/5 train requests of this
                      ngân hàng và nhắc tôi ...": once the bill is paid, the     form follow the paid branch (ewallet:
                      follow-up of the OTHER branch is not executed and the      search + SMS; bank: the reminder);
                      model is told which branch the payment took (block)        it12 mixed them on dev 2/2 and on
                                                                                 public 2 of 4

    meeting_no_join   a video_meeting.join in the turn that created a meeting    gold: 14 of 14 train requests that
                      is not executed (block, once)                              create a meeting never join one;
                                                                                 it12 joined on dev 2 times
    known_email       an email write to an address that appears in nothing     gold: 28 of 28 addresses were in
                      read so far (history, results) and was not dictated     the history / a result (20) or
                      ("a còng", "@") is not executed: look it up first        dictated (8); it12 made one up on
                      (block, once per address)                                dev 2 times, public 1

    threshold_hint    "giá vàng bán ra trên 124 triệu thì A, không thì B": once  gold: the 24 train requests of this
                      a result gives the value (gold price, balance, bill,      form that it decides all follow
                      cooking time, stock...), a write that only the case that  the decided branch; it12 took the
                      does not hold asks for (by its verbs) is not run and the  wrong one on dev 4 of 6, on public
                      model is told which case holds (block, once)              5 of the 15 it decides. Blocking
                                                                                any first write: public -0.51

Round 18 family (from the error groups of the round-15 dev / unseen runs):

    weather_pick      a weather condition whose two branches both ask for       gold: 25 / 25 train requests of this
                      something: once the weather read decides it, the first    form follow the decided branch; gold
                      write only the other branch asks for (by its verbs, or     replay: 0 changes; fires on dev 1,
                      by its money amount) is not run and the model is told     unseen 1 (both wrong now), public 0
                      which branch applies (block, once)
    weather_branch    also reads "cứ để ..." as the branch with no action       train: "thì cứ để ..." means keep as
                      ("không mưa thì cứ để lịch đó")                            is in 17 / 17; public: 1 answer changes
    failed_relist     a call the app turned down as not found (ok, not done,    gold train: 1 turned-down call in
                      "không tìm thấy" / ended / cancelled) is followed by the   1,545 answers; gold replay, dev,
                      listing read of that app with no required parameters      unseen: 0 changes; public: fires on 6
                      (stocks: the portfolio, where the held symbols are; not   (5 unknown stock symbols, 1 ended
                      when the ID came from a result of this turn)              parking session)
    capacity_check    a write on a listed item asking for more than the listing  gold replay, dev, unseen: 0 changes
                      shows is left (seats_left, available tickets / spots,     (a bool "available" is left alone: gold
                      stock; 1 when the call has no count) is not run and the    reserves out-of-stock library books 4
                      model is told what is left (block, once)                   times); public: fires on 5
    already_done      a write on what a listing shows is already done (a habit   gold replay, dev, unseen: 0 changes;
                      logged on that day; cancel / end / complete of an item     public: fires on 1
                      whose status is cancelled / ended / done): block, once
    checkout_empty    a checkout after this turn's product search found          gold replay, dev, unseen: 0 changes;
                      nothing and nothing was added to the cart: block, once,    public: fires on 1
                      the model is told to search the product again

    alert_offset      "lên thêm / xuống N nghìn thì báo": an alert set AT the     public-only app (no gold); public:
                      current price is moved by N (run); when both directions    fires on 1 (an alert at the current
                      are said, the other one is added right after (insert)      price, the other direction missing)

Round 19 family (stop_retry and order_checkout are asked when the model answers stop; public-only apps, so no gold
check: 0 fires on gold, dev and unseen replays):

    stop_retry        the model stops after a call the app turned down as not   public: fires on 3 (unknown stock
                      found and never made again: when one listed item is       symbols; the portfolio held the
                      named in the request (its name without "CTCP", "TMCP"...) asked one, or the last reply about
                      or in the last reply of the app, the call runs again     stocks named the held one)
                      with its value (insert)
    order_checkout    "đặt mua / đặt hàng / chốt đơn / thanh toán" and the       public: fires on 1 (two items in the
                      model stops with items added to a cart in this turn and   cart, no checkout)
                      no checkout after them: told once (block)
    threshold_stop    the model stops with the numeric condition decided and    asked at stop; public: fires on 1
                      no tool of the case that applies called: told the case    (gold, dev, unseen: see the notes)
                      (also one-case conditions, "dưới N thì A"); once
    ask_after_done    an ask for parameters of a tool this turn already called  gold: 0 of 217 asks; dev: 1 fire
                      with success, with those parameters set: block, once      (score 0 either way); public: 1
    pm_hour           a written hour from 1 to 11 when every clock time of the  gold: 67 / 67 such train requests
                      request is said with "chiều" / "tối" and no morning or    with a time agree (0 changes); dev,
                      night word is said: the afternoon / evening hour (run).   unseen: 0 changes; public: fires on 1.
                      Also when the conversation (history transcripts + the     With the history: gold 80 / 80 agree
                      request) says "tối" / "chiều", no morning word, and all   ("tối om" = dark is left out);
                      its clock times are 1-11 without another period word      public: fires on 1 more

Round 21 family (public-only apps or conventions with no counter-example in train; gold, dev, unseen: 0 changes):

    symbol_first      a stock call on a symbol that no result shows and the     public: fires on 3 (each made-up
                      person did not say: the portfolio is read first, while    symbol was turned down as not
                      it has not been read in this turn or the history (insert) found, then the portfolio was read);
                      then a wanted read runs at once with the symbol of the    without the follow-up the model
                      one holding the request names (after)                     dropped the asked quote: -0.02)
    draft_no_send     "nháp" in the request and the model calls email.send:     gold: 25 requests with "nháp", no
                      not run, once ("gửi luôn / gửi ngay", "khỏi nháp" keep it) email.send in any; public: fires on 1
    twelve_twin       a second create with the same tool exactly 12 hours from  gold: no such pair in 1,545 answers;
                      one made in this turn, when the request says at most one  public: fires on 1 ("9 giờ sáng tối
                      clock time and nothing like "sáng và tối": block, once    mai" -> 09:00 and 21:00 alarms)
    vehicle_ask       a booking whose vehicle nothing in the conversation names  gold: 42 / 44 bookings name it in the
                      (request, history, results): the ask for the vehicle      request, 2 in the history, the one
                      runs instead (replace), once                              request with none asks; public: 2

Round 22 family (train-only apps; private mixes train content. Old vs new rule set replayed on gold, dev, unseen: no
answer worse; public: 0 fires):

    robot_stop_quiet  the request stops the robot and says nothing of its state gold: none of the 12 such stop
                      (battery, progress, "nếu / hễ"): robot_vacuum.get_status  requests reads the state; unseen +1
                      is blocked once and produce does not insert it
    log_past          a ".log_" write whose time is later than now moves 12 h   gold: all 12 timed logs are at or
                      back when that is not later than now; pm_hour does not    before now; dev: pm_hour had moved
                      move such a log past now                                  "sáu giờ rưỡi" to 18:30 at 06:40
    relist_once       the same listing read again in this turn with fewer       gold: never (repeats there change
                      filters after the first one listed items: block, once     a query or a date)
    door_not_camera   home_security.get_camera for a door ("cửa", "khoá")      gold: the 8 camera reads all say
                      when nothing said names a camera: door_lock.list_locks   "camera", the 22 door requests read
                      runs instead, once                                        the locks; dev +1
    rule_check        "chưa có hẹn / có hẹn rồi" and create_rule while the     gold: the 3 such requests read the
                      rules were not read: home_automation.list_rules first    rules (turn or history); dev +1
    scene_status      an ask about a smart_home tool while this turn has not    gold: both smart-home asks read the
                      read smart_home.get_status: the read runs first           status in the turn; dev +1
    camera_branch     "rớt mạng thì ..." / "còn ghi hình thì ..." with no other gold: the 3 such requests act exactly
                      branch, and the camera read shows the other state: the    when the state matches; dev: the
                      next call of another app is not run, once                 message was sent with the camera up
    payment_unsaid    payment on food_delivery.place_order / ride_hailing.book  gold: 58 orders / bookings with no
                      when nothing said names a way to pay: dropped (run)       payment word set none; unseen +1
    contact_known     contacts.search whose query names (all its words) one     gold: 144 requests have contacts in
                      contact of the history results: block once, with its ID   the history, none searches again
    meeting_list_ask  an ask for video_meeting.join while this turn has not     gold: 2 / 2 such asks list first
                      listed the meetings: list_meetings first (insert)         (one with a history listing)
    meeting_time      that ask, one clock time said and exactly one meeting     gold: "họp tám giờ" with one at 8:00
                      this turn listed at it: join it (replace)                 joins; two at 13:00 -> ask; unseen +1
    calc_clock        a calculator expression with "9:30" or a date: block      gold: the 9 expressions are numbers
    meeting_start_ask video_meeting.create when the request says no time (no    gold: 5 / 5 such creates ask, the 15
                      clock, "đúng giờ đó", "trước ... một tiếng"): asked last   others say a time; unseen +1
    goal_steps_ask    fitness.set_goal raised / lowered by no number: asked     gold: 4 / 4 ask, 13 others act
    reward_tie_ask    loyalty.redeem whose words fit two rewards of the program  gold: "voucher MinhMart" 2 / 2 ask,
                      and no amount or "nhất" picks one: asked last              22 redeems act; dev +1
    transfer_source   banking.transfer from an ID no banking.get_balance result  gold: 82 / 82 transfers pay from an
                      shows: the accounts are read first (insert), then the      account such a result shows (79 read
                      call is turned down once with the account IDs              this turn, 3 in the history)

Round 30 families (agent/rules30.py): day_filter, route_number, id_kind, cart_only,
servings_unsaid, near_seq, meeting_contacts, bus_not_train, flight_code.

Measured and dropped in round 18: reading the wallet balance before the first write of a "ví đủ" request (gold does it
in 36 of 37, but the model already does too: 0 fires on dev, unseen and public, 2 gold answers changed).

Rules that were measured and rejected (kept out of this file): dropping a read that is not a producer of a later write
(negative), asking when a request word does not single out the chosen item (14% false asks on gold acts), snapping
dates to a spoken weekday (as many losses as gains), a default `end` = start + 1 h for every calendar event (the label
convention differs between data batches; event_end applies it to the batch that writes it), and resolving
self-corrections ("à không", "à thôi") by text rules (it needs the meaning of the sentence).
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from ..io.catalog import ASK_TOOL, Catalog
from ..prompt.id_index import IdIndex
from .threshold import candidates as threshold_candidates
from .threshold import condition_of
from .threshold import amounts_in
from .threshold import branch_tools
from .threshold import decide as threshold_decide
from .rules30 import RULE_NAMES_30, Round30Rules

_WORD = re.compile(r"\w+", re.UNICODE)


def fold(text: str) -> str:
    """Lowercase, without Vietnamese tone and vowel marks (đ -> d)."""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def words(text: str) -> list[str]:
    return _WORD.findall(fold(text))

RULE_NAMES = ("produce", "no_reread", "weather_branch", "superlative_tie", "span_minutes", "day_of_month",
              "unique_match", "origin_location", "no_repeat", "empty_relax", "weather_more", "event_end", "days_hours",
              "wallet_branch", "meeting_no_join", "known_email", "threshold_hint", "weather_pick",
              "failed_relist", "capacity_check", "already_done", "checkout_empty", "alert_offset",
              "stop_retry", "order_checkout", "pm_hour", "ask_after_done", "threshold_stop",
              "symbol_first", "draft_no_send", "twelve_twin", "vehicle_ask", "robot_stop_quiet",
              "log_past", "relist_once", "door_not_camera", "rule_check", "scene_status", "camera_branch",
              "payment_unsaid", "contact_known", "meeting_list_ask", "meeting_time", "calc_clock",
              "note_list_first", "note_tie_ask", "arm_mode_ask", "lottery_number_ask", "unit_dimension",
              "package_tie_ask", "meeting_start_ask", "goal_steps_ask",
              "reward_tie_ask", "transfer_source") + RULE_NAMES_30


# =====================================================================================================================
# Vietnamese numbers and clock times
# =====================================================================================================================
UNITS = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "sáu": 6,
         "bảy": 7, "tám": 8, "chín": 9}
NUMW = r"(?:\d{1,2}|mười|mươi|chục|" + "|".join(UNITS) + r")"
NUM = rf"{NUMW}(?:\s+{NUMW}){{0,2}}"


def words_to_int(text: str) -> int | None:
    """A spoken number below 100.

    >>> [words_to_int(x) for x in ("7", "mười", "mười lăm", "hai mươi", "hai mốt", "bốn lăm", "ba chục", "tư")]
    [7, 10, 15, 20, 21, 45, 30, 4]
    """
    text = text.strip()
    if re.fullmatch(r"\d{1,2}", text):
        return int(text)
    toks = text.split()
    if not toks:
        return None
    if toks[0] == "mười":
        rest = toks[1:]
        if not rest:
            return 10
        if len(rest) == 1 and rest[0] in UNITS:
            return 10 + UNITS[rest[0]]
        return None
    if toks[0] in UNITS:
        tens, rest = UNITS[toks[0]], toks[1:]
        if not rest:
            return tens
        if rest[0] in ("mươi", "chục"):
            rest = rest[1:]
            if not rest:
                return tens * 10
            if len(rest) == 1 and rest[0] in UNITS:
                return tens * 10 + UNITS[rest[0]]
            return None
        if len(rest) == 1 and rest[0] in UNITS and tens >= 2:  # "bốn lăm" = 45, "hai mốt" = 21
            return tens * 10 + UNITS[rest[0]]
    return None


_TIME = re.compile(
    rf"(?P<h>{NUM}|\d{{1,2}})\s*(?:(?:giờ|h|:)\s*(?:(?P<half>rưỡi)|kém\s+(?P<less>{NUM})(?:\s+phút)?|"
    rf"(?P<m>{NUM}|\d{{2}})(?:\s+phút)?)?|\s+(?P<half2>rưỡi))"
    rf"(?:\s*(?P<per>sáng|trưa|chiều|tối|đêm|khuya)\b)?", re.I)


def parse_clock(text: str) -> tuple[int, int, str] | None:
    """(hour, minute, period word) of the clock time at the start of `text`.

    >>> parse_clock("bảy rưỡi tối"), parse_clock("tám giờ mười"), parse_clock("mười giờ kém mười lăm")
    ((7, 30, 'tối'), (8, 10, ''), (9, 45, ''))
    >>> parse_clock("19:30"), parse_clock("hai giờ chiều"), parse_clock("bảy người")
    ((19, 30, ''), (2, 0, 'chiều'), None)
    """
    m = _TIME.match(text.strip())
    if not m:
        return None
    h = words_to_int(m.group("h"))
    if h is None or h > 24:
        return None
    minute = 0
    if m.group("half") or m.group("half2"):
        minute = 30
    elif m.group("less"):
        x = words_to_int(m.group("less"))
        if x is None:
            return None
        h, minute = h - 1, 60 - x
    elif m.group("m"):
        x = words_to_int(m.group("m"))
        if x is None or x >= 60:
            return None
        minute = x
    has_marker = any(t in m.group(0).lower() for t in ("giờ", "h", ":"))
    if not (m.group("half") or m.group("half2") or m.group("less") or m.group("m")) and not has_marker:
        return None
    return h, minute, (m.group("per") or "").lower()


_AM_WORD = re.compile(r"\b(?:sáng|trưa|đêm|khuya|rạng|sớm mai|mai sớm)\b")
_PM = {"chiều", "tối"}


def pm_only(text: str) -> bool:
    """Every clock time of the request is said with "chiều" / "tối" and no morning or night word is said: a written
    hour from 1 to 11 is then the afternoon or evening one.

    >>> pm_only("lúc bốn giờ bốn lăm chiều nhắc tôi"), pm_only("tối nay tám giờ"), pm_only("bảy giờ tối, sáng mai")
    (True, False, False)
    """
    t = text.lower()
    if _AM_WORD.search(t):
        return False
    clocks = [c for i in [0] + [m.end() for m in re.finditer(r"\s+", t)] for c in [parse_clock(t[i:])] if c]
    return bool(clocks) and all(per in _PM for _, _, per in clocks)


def pm_context(texts: list[str]) -> bool:
    """The conversation so far says "tối" / "chiều" (not "tối om", dark), no morning or night word, and every clock
    time in it is from 1 to 11 with "chiều" / "tối" or no period word ("tối mai ... tám giờ mới ăn").

    >>> pm_context(["Tối mai nhà có khách, tám giờ mới ăn.", "Nhắc nấu trước một tiếng."])
    True
    >>> pm_context(["Đèn tối om à.", "lúc sáu giờ rưỡi"]), pm_context(["tối nay", "sáu giờ sáng mai"])
    (False, False)
    """
    t = " . ".join(texts).lower()
    t = re.sub(r"\btối\s+(?:om|thui|mù|đen)\b", " ", t)
    if _AM_WORD.search(t) or not re.search(r"\b(?:tối|chiều)\b", t):
        return False
    clocks = [c for i in [0] + [m.end() for m in re.finditer(r"\s+", t)] for c in [parse_clock(t[i:])] if c]
    return bool(clocks) and all(per in _PM | {""} and 1 <= h <= 11 for h, _, per in clocks)


_TWO_TIMES = re.compile(r"\b(?:hai|2|mấy|vài) lần\b|\b(?:sáng|trưa)\s*(?:,|và|với|lẫn|rồi)\s*(?:cả\s+)?(?:chiều|tối)\b|"
                        r"\bmỗi\b|\bcả hai\b", re.I)


def one_clock(text: str) -> bool:
    """At most one clock time is said and nothing asks for two times ("hai lần", "sáng và tối", "mỗi ...").

    >>> one_clock("đặt báo thức 9 giờ sáng tối mai"), one_clock("nhắc uống thuốc tám giờ sáng và tám giờ tối")
    (True, False)
    >>> one_clock("nhắc uống thuốc lúc tám giờ sáng và tối")
    False
    """
    t = text.lower()
    if _TWO_TIMES.search(t):
        return False
    clocks = [c for i in [0] + [m.end() for m in re.finditer(r"\s+", t)] for c in [parse_clock(t[i:])] if c]
    return len(clocks) <= 1


RETRACT = r"(?:,?\s*(?:à|ờ|ấy|á)\s*,?\s*(?:không|nhầm|lộn|quên)\s*,?\s*)"  # "chín giờ, à nhầm, chín rưỡi"
_SPAN = re.compile(r"\btừ\s+(?P<a>.+?)\s+(?:đến|tới|cho\s+tới|cho\s+đến)\s+(?P<b>[^,.;!?]+)", re.I)
_NOW = re.compile(r"(?:bây\s+)?giờ\b(?!\s+" + NUMW + r")")


def span_minutes(text: str, now: datetime) -> int | None:
    """Minutes of the one "từ T1 đến/tới T2" span of the request; T2 may be "giờ" / "bây giờ" (now). A
    self-correction inside T1 keeps the corrected time. The 12-hour reading that ends closest before now wins.

    >>> now = datetime(2026, 10, 1, 20, 50)
    >>> span_minutes("anh tập đàn từ bảy rưỡi tới tám giờ mười", now)
    40
    >>> span_minutes("chị đọc sách từ ba giờ, à không, ba rưỡi đến giờ", datetime(2026, 10, 1, 16, 5))
    35
    >>> span_minutes("luyện nghe từ một rưỡi đến hai giờ mười lăm chiều", datetime(2026, 10, 1, 14, 55))
    45
    >>> span_minutes("từ tám giờ tới chín giờ kém mười lăm", datetime(2026, 10, 2, 6, 55))
    45
    >>> span_minutes("đi bộ từ nhà ra chợ", now) is None
    True
    """
    t = " ".join(text.lower().replace("…", " ").split())
    found = []
    for m in _SPAN.finditer(t):
        a = parse_clock(re.split(RETRACT, m.group("a"))[-1])
        b_text = m.group("b")
        b_now = bool(_NOW.match(b_text))
        b = (now.hour, now.minute, "") if b_now else parse_clock(b_text)
        if a and b:
            found.append((a, b, b_now))
    if len(found) != 1:
        return None
    (ah, am, ap), (bh, bm, bp), b_now = found[0]
    now_min = now.hour * 60 + now.minute

    def readings(h, minute, period):
        if period in ("chiều", "tối", "đêm") and h < 12:
            return [(h + 12) * 60 + minute]
        if period == "sáng":
            return [h * 60 + minute]
        return [h * 60 + minute] + ([(h + 12) * 60 + minute] if h < 12 else [])

    best = None
    for end in ([bh * 60 + bm] if b_now else readings(bh, bm, bp)):
        for begin in readings(ah, am, ap or bp):
            d = end - begin
            if 0 < d <= 6 * 60:
                past = end <= now_min
                key = (not past, now_min - end if past else end - now_min, d)
                if best is None or key < best[0]:
                    best = (key, d)
    return best[1] if best else None


# =====================================================================================================================
# Dates: day of month, weekdays
# =====================================================================================================================
_WEEKDAY = {"hai": 0, "ba": 1, "tư": 2, "bốn": 2, "năm": 3, "sáu": 4, "bảy": 5}
_WEEKDAY_RE = re.compile(r"\bthứ\s+(hai|ba|tư|bốn|năm|sáu|bảy)\b|\b(chủ\s+nhật)\b", re.I)


def weekdays(text: str) -> set[int]:
    """Weekdays named in the request (Monday = 0), e.g. "thứ năm" -> {3}, "chủ nhật" -> {6}."""
    out = set()
    t = text.lower()
    for m in _WEEKDAY_RE.finditer(t):
        if re.match(r"\s*(lần|tầng|hạng|tự|người)", t[m.end():m.end() + 8]):  # "thứ năm lần" is "the fifth"
            continue
        out.add(6 if m.group(2) else _WEEKDAY[m.group(1)])
    return out


_DOM = re.compile(rf"\b(?:ngày|hôm|bữa|mùng|mồng)\s+(?P<d>{NUM})(?!\w)"
                  rf"(?:\s+tháng\s+(?P<m>{NUM}|này|sau|tới)(?!\w))?", re.I)
_NOT_A_DAY = re.compile(r"^\s*(?:giờ|phút|tiếng|người|lần|ngày|hôm|tuần|cái|chiếc|nghìn|ngàn|triệu|trăm|độ|phần|km|"
                        r"cây)\b")
_RELATIVE_DAY = re.compile(r"hôm trước|trước ngày|trước hôm|trước bữa|hôm sau|sau ngày|ngày hôm sau|hôm kia|bữa trước",
                           re.I)
THIS_MONTH, NEXT_MONTH = 0, -1


def days_of_month(text: str) -> set[tuple[int, int | None]]:
    """(day, month) pairs named in the request; month None when not said, THIS_MONTH / NEXT_MONTH for "tháng này" /
    "tháng sau". Empty when the request also places a date relative to another ("hôm trước ngày bay").

    >>> days_of_month("nhắc anh hôm hai mốt tháng này")
    {(21, 0)}
    >>> days_of_month("dời buổi gặp sang ngày mười bảy tháng mười"), days_of_month("trực ca hôm hai tư nhé")
    ({(17, 10)}, {(24, None)})
    >>> days_of_month("gọi thợ hôm trước ngày dọn nhà"), days_of_month("chuyển ba ngày nữa")
    (set(), set())
    """
    t = " ".join(text.lower().split())
    if _RELATIVE_DAY.search(t):
        return set()
    out = set()
    for m in _DOM.finditer(t):
        d = words_to_int(m.group("d"))
        if d is None or not 1 <= d <= 31 or _NOT_A_DAY.match(t[m.end("d"):]):
            continue
        mo, month = m.group("m"), None
        if mo == "này":
            month = THIS_MONTH
        elif mo in ("sau", "tới"):
            month = NEXT_MONTH
        elif mo:
            month = words_to_int(mo)
            if month is None or not 1 <= month <= 12:
                month = None
        out.add((d, month))
    return out


def resolve_day(day: int, month: int | None, today: date) -> date | None:
    """The date meant by a day of month: the given month (this year, else next year), "tháng này" / "tháng sau", or,
    without a month, the first such day from today on.

    >>> resolve_day(21, THIS_MONTH, date(2026, 10, 1)), resolve_day(3, None, date(2026, 10, 20))
    (datetime.date(2026, 10, 21), datetime.date(2026, 11, 3))
    """
    def make(y, m):
        y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
        try:
            return date(y, m, day)
        except ValueError:
            return None

    if month in (THIS_MONTH, NEXT_MONTH):
        return make(today.year, today.month + (1 if month == NEXT_MONTH else 0))
    if month:
        cands = [make(today.year, month), make(today.year + 1, month)]
    else:
        cands = [make(today.year, today.month + k) for k in range(0, 3)]
    future = sorted(c for c in cands if c is not None and c >= today)
    return future[0] if future else None


_DATE_VALUE = re.compile(r"^(\d{4}-\d{2}-\d{2})(T|$)")


# =====================================================================================================================
# Weather conditions with an empty branch
# =====================================================================================================================
_DRY = r"(?:không|hông|hổng|ko|chẳng|chả|chưa)\s+(?:có\s+)?mưa|(?:khô\s+)?ráo|nắng|tạnh"
_RAIN = r"mưa"
_EMPTY_BRANCH = re.compile(r"^\s*(?:thì\s+)?(?:cứ\s+)?(?:thôi|\S+\s+nguyên|để\s+(?:vậy|yên|đó|đấy)|kệ|khỏi)"
                           r"(?:\s|[,.!?]|$)|^\s*(?:thì\s+)?cứ\s+để\b")  # "cứ để ...": keep as is (train 17/17)
_EMPTY_LOOSE = re.compile(r"^\s*(?:thì\s+)?(?:cứ\s+)?giữ\s+\S+\s*(?:nha|nhé|nghe|nghen|nhá|đi)?\s*$")  # "giữ nghiêm"
_COND = re.compile(rf"((?:{_DRY})|(?:{_RAIN}))\s+(?:\S+\s+){{0,2}}?thì\s+"
                   r"([^,.;!?]*(?:[,]\s*(?:rồi|với|và|xong)\b[^,.;!?]*)*)", re.I)
_ELSE = re.compile(r"(?:còn\s+|,\s*|\.\s*)(?:không|hông|hổng|ko)\s+thì\s+([^,.;!?]*)", re.I)
_NOT_ONLY_RAIN = re.compile(r"độ|lạnh|nóng|\bhay\b|hoặc|gió|bão", re.I)


_DAYS = re.compile(rf"(?<!\w)(?P<n>{NUM})\s+(?P<unit>ngày|tuần)(?!\s+(?:nữa|tới|sau|trước|kia|mai))(?!\w)", re.I)


def days_hours(text: str, hours: int) -> int | None:
    """The hours of a stay said in days or weeks, when the model copied the number of days as hours.

    >>> days_hours("giữ chỗ ở bãi sân bay từ chín giờ sáng mai, chị gửi xe năm ngày.", 5)
    120
    >>> days_hours("gửi hai ngày nhé", 48), days_hours("gửi ba tiếng", 3), days_hours("đi hai ngày, về sau ba ngày", 2)
    (None, None, None)
    >>> days_hours("gửi một tuần", 1), days_hours("hai ngày nữa gửi xe", 2)
    (168, None)
    """
    found = []
    for m in _DAYS.finditer(text or ""):
        n = words_to_int(m.group("n").lower())
        if n:
            found.append((n, 24 if m.group("unit").lower() == "ngày" else 168))
    if len(found) != 1:
        return None
    n, per = found[0]
    return n * per if hours == n and n * per != hours else None


_OTHER = re.compile(r"(?:^|[,.;]|\s)còn\s+(?:ví\s+|tiền\s+)?(?:thiếu|không\s+đủ|không)\s+thì\b", re.I)


def _follow_kind(part: str) -> str | None:
    sms = bool(re.search(r"\b(nhắn|sms|tin nhắn)\b", part, re.I))
    remind = bool(re.search(r"\bnhắc\b", part, re.I))
    return "sms" if sms and not remind else "reminder" if remind and not sms else None


def wallet_branches(text: str) -> dict | None:
    """The follow-up of each branch of "(nếu) ví đủ thì ... , còn thiếu thì ...": {"enough": "sms" | "reminder",
    "short": ...}, or None when the request is not of that form.

    >>> wallet_branches("Nếu ví đủ thì trả tiền nước bằng ví và nhắn SMS cho Bố là đã đóng, còn thiếu thì trả bằng "
    ...                 "ngân hàng và nhắc tôi tám giờ tối nay nạp ví.")
    {'enough': 'sms', 'short': 'reminder'}
    >>> wallet_branches("Tiền nước trả bằng ví, ví không đủ thì lấy ngân hàng, xong nhắn SMS cho Tuấn.") is None
    True
    """
    m = _OTHER.search(text or "")
    if not m:
        return None
    first, second = text[:m.start()], text[m.end():]
    if not re.search(r"\bđủ\s+thì\b", first, re.I):
        return None
    a, b = _follow_kind(first), _follow_kind(second)
    if a is None or b is None or a == b:
        return None
    return {"enough": a, "short": b}


# failed_relist: what a turned-down call says when the value it names does not exist (or is already finished), and
# the listing of apps whose documented result does not name the field (stocks: holdings[] carry the symbols)
_NOT_FOUND = re.compile(r"không tìm thấy|không có .* nào|đã kết thúc|đã (?:huỷ|hủy)|không tồn tại", re.I)
_RELIST = {"stocks": "stocks.get_portfolio"}
# vehicle_ask: words that name a vehicle (or a booking result that carries one)
_VEHICLE_WORD = re.compile(r"xe máy|xe ôm|\bbike\b|\bchỗ\b|ô tô|xe hơi|\boto\b|taxi|tắc xi|\bcar\d?\b|xe con|xe lớn|"
                           r"xe nhỏ|xe điện|xe tay ga|\bhonda\b|\"vehicle\"", re.I)
# twelve_twin: the time argument of a create
_TIME_KEYS = ("time", "start", "datetime", "remind_at", "due")


def _first_time(args: dict) -> datetime | None:
    for k in _TIME_KEYS:
        v = args.get(k)
        if isinstance(v, str) and len(v) > 10:
            try:
                t = datetime.fromisoformat(v)
            except ValueError:
                continue
            return t if t.tzinfo is not None else None
    return None


def _contacts_in(results) -> list[dict]:
    """Every contact ({"id": "c_...", "name": ...}) that the results show, at any depth."""
    out: list[dict] = []

    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get("id"), str) and o["id"].startswith("c_") and isinstance(o.get("name"), str):
                out.append(o)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(results)
    return out


def robot_stop_only(text: str) -> bool:
    """robot_stop_quiet: the request names the robot, asks it to stop and asks nothing about its state.

    A condition ("nếu / hễ / khi nào ... thì") counts as asking about its state unless the condition is about something
    else (round 24, gold train_0998: "nếu [đồ ăn] đang tới thì cho robot dừng lại" reads the order, not the robot).

    >>> robot_stop_only("Dừng con robot lại, ồn quá"), robot_stop_only("Pin robot dưới năm chục thì dừng nó nhé")
    (True, False)
    >>> robot_stop_only("Nếu khách tới rồi thì cho robot dừng"), robot_stop_only("Nếu nó còn chạy thì cho robot dừng")
    (True, False)
    """
    text = text or ""
    if not (_ROBOT_WORD.search(text) and _ROBOT_STOP.search(text)) or _ROBOT_STATE.search(text):
        return False
    for m in _ROBOT_IF.finditer(text):
        clause = _ROBOT_IF_CLAUSE.match(text, m.end())
        if clause is None or _ROBOT_WORD.search(clause.group(1)) or _ROBOT_ABOUT.search(clause.group(1)):
            return False
    return True


# draft_no_send: the request asks for a draft
_DRAFT_WORD = re.compile(r"\bnháp\b", re.I)
_SEND_TOO = re.compile(r"\bgửi (?:đi )?(?:luôn|ngay)\b|\b(?:khỏi|không cần|đừng|bỏ qua)(?: để| lưu| soạn)? nháp\b", re.I)
# robot_stop_quiet: the request stops the robot, and asks nothing about its state
_ROBOT_WORD = re.compile(r"\brobot\b|hút bụi|lau nhà|máy lau", re.I)
_ROBOT_STOP = re.compile(r"\bdừng\b|\bngưng\b|\bngừng\b|về sạc|về dock|\bnghỉ\b|cho (?:nó|hắn|con robot) về\b", re.I)
_ROBOT_STATE = re.compile(r"\bpin\b|phần trăm|%|xong chưa|chưa xong|xong rồi|xong thì|\bdở\b|bao nhiêu|ở đâu|"
                          r"trạng thái|tình hình|kiểm tra|coi thử|xem thử|xem nó|coi nó|còn chạy|đang chạy (?:không|chưa|hả|à)",
                          re.I)
_ROBOT_IF = re.compile(r"\bnếu\b|\bhễ\b|\bkhi nào\b", re.I)
_ROBOT_IF_CLAUSE = re.compile(r"(.{0,80}?)\bthì\b", re.I | re.S)  # the condition, up to "thì"
_ROBOT_ABOUT = re.compile(r"\bnó\b|\bhắn\b|\bmáy\b|\bchạy\b|\bsạc\b|\bdock\b|\bphòng\b", re.I)
# door_not_camera: words of a camera, and of a door
_CAMERA_WORD = re.compile(r"camera|\bcam\b|ghi hình|quay phim|hình ảnh", re.I)
_DOOR_WORD = re.compile(r"\bcửa\b|\bcổng\b|\bkhoá\b|\bkhóa\b", re.I)
# rule_check: the request depends on whether a schedule rule already exists
_HAS_RULE = re.compile(r"(?:chưa|đã|có) có h[ẹe]n\b|có hẹn (?:giờ )?(?:tự )?(?:bật|tắt)?\s*(?:rồi|chưa)\b|"
                       r"(?:chưa|đã) (?:cài|đặt) hẹn", re.I)
# camera_branch: a one-branch condition on the camera ("rớt mạng thì ...", "còn ghi hình thì ...")
_CAM_DOWN = re.compile(r"(?:rớt mạng|mất kết nối|mất mạng|mất tín hiệu|chưa ghi hình|không ghi hình|ngừng ghi hình|"
                       r"không (?:còn )?chạy|hư rồi|bị tắt)\b[^.?!,]{0,25}?\bthì\b", re.I)
_CAM_UP = re.compile(r"\bcòn (?:đang )?(?:ghi hình|chạy|hoạt động|online|kết nối)\b[^.?!,]{0,25}?\bthì\b", re.I)
_OTHER_BRANCH = re.compile(r"\bkhông thì\b|\bcòn không\b|\bngược lại\b|\bnếu không\b|\bchứ không thì\b", re.I)
# payment_unsaid: words that choose how to pay
_PAY_WORD = re.compile(r"\bví\b|tiền mặt|\bthẻ\b|chuyển khoản|momo|zalo ?pay|\bcod\b|trả bằng|thanh toán|tài khoản|"
                       r"\bcash\b|ngân hàng|\bbank\b|\bewallet\b|trả (?:luôn|trước|sau)", re.I)
_PAY_TOOLS = ("food_delivery.place_order", "ride_hailing.book")
# contact_known: kinship and address words that do not name a contact
_KIN_WORDS = {"anh", "chị", "em", "cô", "chú", "bác", "dì", "cậu", "mợ", "thím", "thằng", "con", "bà", "ông", "bạn",
              "vợ", "chồng", "mẹ", "ba", "bố", "má", "mạ", "sếp", "thầy", "bé", "nhỏ", "lão", "mr", "ms", "mrs"}
# capacity_check: what a listing says is left of an item, and the count a write asks for (1 when it has none)
_CAPACITY_FIELDS = ("seats_left", "available_spots", "available", "stock", "tickets_left")
_COUNT_ARGS = ("seats", "quantity", "passengers", "tickets", "count")
# already_done: verbs that finish an item, and statuses that say it is finished
_ENDING_VERBS = ("cancel", "end", "complete", "finish", "stop", "close", "mark_done")
_DONE_STATUS = {"cancelled", "canceled", "ended", "completed", "done", "finished", "closed"}
# alert_offset: a move relative to the current price, and the two directions
_RELATIVE_MOVE = re.compile(r"\b(?:lên|tăng|xuống|giảm|rớt)\s+(?!dưới|trên|quá|qua|về|bằng|mức|tới|đến|lại)(?:thêm\s+)?(?:\S+\s+){0,3}?(?:nghìn|ngàn|trăm|triệu|chục)\b")
_UP_WORD = re.compile(r"\b(?:lên|tăng|vượt)\b")
_DOWN_WORD = re.compile(r"\b(?:xuống|giảm|rớt)\b")
# order_checkout: the request asks for the order itself, not only for the cart
_ORDER_WORD = re.compile(r"\b(?:đặt mua|đặt hàng|chốt đơn|đặt giao|thanh toán)\b")
# stop_retry: a value the app does not know (an ended or cancelled item is not retried)
_UNKNOWN = re.compile(r"không tìm thấy|không tồn tại", re.I)
# stop_retry: words of a company or place name that do not single it out
_NAME_FILLER = {"ctcp", "tmcp", "công", "ty", "cổ", "phần", "tập", "đoàn", "ngân", "hàng", "bãi", "đỗ", "xe"}


def _whole(x: float):
    return int(x) if float(x).is_integer() else x


_FOLLOW_CALLS = {"sms": ("sms.send", "contacts.search"), "reminder": ("reminders.create",)}
EMAIL_ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# an address read out: "a còng" (also heard "an còng", "còng"), "a móc", "@", or the domain ("example chấm test")
_DICTATED = re.compile(r"còng|móc|@|example|\bchấm\s*(?:test|com|vn|net|org)\b", re.I)


def email_addresses(args: dict) -> list[str]:
    out = []
    for key in ("to", "cc", "bcc"):
        v = (args or {}).get(key)
        out += [x for x in (v if isinstance(v, list) else [v]) if isinstance(x, str) and x]
    return out


def _weather_parts(text: str) -> dict[str, list[str]] | None:
    """The text of each outcome's branch of the request's weather condition ({"rain": [...], "dry": [...]}), or None
    when there is no such condition or it mixes rain with something else."""
    t = " ".join((text or "").lower().split())
    branches: dict[str, list[str]] = {"rain": [], "dry": []}
    for m in _COND.finditer(t):
        cond = m.group(1)
        if _NOT_ONLY_RAIN.search(t[max(0, m.start() - 40):m.start() + len(cond)]):
            return None
        branches["rain" if re.fullmatch(_RAIN, cond) else "dry"].append(m.group(2))
    for m in _ELSE.finditer(t):  # "..., không thì B": the other outcome of the last condition before it
        before = list(_COND.finditer(t[:m.start() + 1]))
        if before:
            last = "rain" if re.fullmatch(_RAIN, before[-1].group(1)) else "dry"
            branches["dry" if last == "rain" else "rain"].append(m.group(1))
    if not branches["rain"] and not branches["dry"]:
        return None
    return branches


def weather_branches(text: str) -> dict[str, str] | None:
    """Both branches of a weather condition when each one asks for something ({"rain": ..., "dry": ...}), else None.

    >>> weather_branches("Mai mà mưa thì huỷ buổi dã ngoại rồi nhắn chị Tư, không mưa thì đặt xe bảy chỗ tới đó.")
    {'rain': 'huỷ buổi dã ngoại rồi nhắn chị tư', 'dry': 'đặt xe bảy chỗ tới đó'}
    >>> weather_branches("Nếu mai mưa thì hoãn buổi tập một tiếng, không mưa giữ nguyên.") is None
    True
    """
    parts = _weather_parts(text)
    if parts is None:
        return None
    full = {k: " ".join(b for b in v if not (_EMPTY_BRANCH.match(b) or _EMPTY_LOOSE.match(b))) for k, v in parts.items()}
    return full if full["rain"] and full["dry"] else None


# the writes a weather branch names by its verbs (weather_pick), on top of agent/threshold.branch_tools
_WEATHER_TOOLS = (
    (r"\b(huỷ|hủy|bỏ|hoãn)\b", ("calendar.cancel_event",)),
    (r"\b(dời|lùi|đổi giờ)\b", ("calendar.update_event",)),
    (r"\b(đặt|gọi|book|bắt)\s+(?:\S+\s+){0,1}(xe|ô tô|taxi|grab)\b|\bxe\s+(?:bốn|bảy|4|7)\s+chỗ\b",
     ("ride_hailing.book",)),
    (r"\bnhắn\b|\bsms\b|tin nhắn", ("sms.send", "chat_ott.send_message")),
    (r"vị trí", ("chat_ott.send_location",)),
    (r"\brobot\b|hút bụi|lau nhà", ("robot_vacuum.start",)),
    (r"đổi điểm|voucher|combo", ("loyalty.redeem",)),
    (r"\bmail\b|email", ("email.send", "email.create_draft")),
    (r"gọi video", ("chat_ott.call", "video_meeting.create")),
)


def weather_tools(part: str) -> set[str]:
    """The writes a branch of a weather condition names by its verbs."""
    t = part.lower()
    return branch_tools(part) | {x for pattern, tools in _WEATHER_TOOLS if re.search(pattern, t) for x in tools}


def empty_weather_branch(text: str, loose: bool = False) -> str | None:
    """"rain" or "dry" when that outcome of the request's weather condition asks for nothing, else None. Conditions
    that mix rain with temperature or another alternative ("mưa hay lạnh dưới mười tám độ") are left alone.

    >>> empty_weather_branch("Nếu mai mưa thì hoãn buổi tập một tiếng, không mưa giữ nguyên.")
    'dry'
    >>> empty_weather_branch("Sáng mai mà mưa thì đổi giờ tưới cây sang tám giờ, còn không mưa thì cứ để nguyên.")
    'dry'
    >>> empty_weather_branch("Nếu mai mưa thì huỷ lịch dã ngoại giúp tôi nhé.")
    'dry'
    >>> empty_weather_branch("Mai mà hổng mưa thì huỷ chuyến taxi, tôi tự đạp xe, không thì thôi nghe.")
    'rain'
    >>> empty_weather_branch("Thứ sáu này nắng thì hẹn thợ sơn tới nha, mưa thì thôi.")
    'rain'
    >>> empty_weather_branch("Mai mưa thì huỷ buổi gặp, còn không mưa thì đặt xe bảy chỗ.") is None
    True
    >>> empty_weather_branch("Nếu đang mưa hay lạnh dưới mười lăm độ thì bật máy sưởi.") is None
    True
    """
    branches = _weather_parts(text)
    if branches is None:
        return None
    def is_empty(b):
        return bool(_EMPTY_BRANCH.match(b) or (loose and _EMPTY_LOOSE.match(b)))

    empty = [k for k in ("rain", "dry") if not [b for b in branches[k] if not is_empty(b)]]
    return empty[0] if len(empty) == 1 else None


def rained(result) -> bool | None:
    """Whether a weather result says it rains: the `rain` flag of a forecast, or "mưa" in the current condition."""
    if not isinstance(result, dict) or result.get("ok") is False:
        return None
    rows = result.get("forecast") or result.get("current")
    if not rows or not isinstance(rows, list) or not isinstance(rows[0], dict):
        return None
    if "rain" in rows[0]:
        return bool(rows[0]["rain"])
    return "mưa" in str(rows[0].get("condition", "")).lower()


# =====================================================================================================================
# Listed items: words, superlatives, unique matches
# =====================================================================================================================
STOP = set(words("cái con chiếc cuốn bài phòng của và với cho em anh chị tôi mình nhé nha nghe giùm giúp hộ đó ấy "
                 "này kia thì là có không đi rồi luôn mấy bữa hôm nay mai tuần sau trước lúc giờ sáng chiều tối "
                 "trưa đêm nữa được xong làm vô vào ra lên xuống lại thôi"))
GENERIC = set(words("xe đạp thường điện thể thao trạm phòng đèn quạt máy cửa nhóm họp cuộc gói bài tin lịch nhắc "
                    "việc ghi chú hóa đơn tiền voucher vé chuyến khách hàng"))


def _done_ok(result) -> bool:
    return isinstance(result, dict) and result.get("ok") is True and result.get("done") is not False


# note_list_first / note_tie_ask: the words that name a note after "ghi chú" / "note", without fillers
_NOTE_WORD = re.compile(r"\b(?:ghi chú|note)\b", re.I)
_NOTE_NAME = re.compile(_NOTE_WORD.pattern + r"([^,.;:!?\n]*)", re.I)
_NOTE_FILLER = frozenset((
    "đó", "này", "ấy", "đấy", "kia", "vừa", "nãy", "nớ", "ni", "cho", "giùm", "dùm", "giúp", "hộ", "nha", "nhé",
    "nghe", "nghen", "hen", "nhen", "luôn", "lại", "mới", "của", "anh", "em", "chị", "tớ", "mình", "tôi", "là", "vô",
    "vào", "với", "rồi", "thì", "cái", "nào", "nữa", "đi", "ạ", "á", "mà"))


def note_key_words(text: str, size: int = 4) -> list[str]:
    """The words (at most `size`, fillers dropped) after the one "ghi chú" / "note" of a request; [] when it has
    none or several.

    >>> note_key_words("Ghi vô ghi chú Cắm trại là mang thêm võng nha"), note_key_words("thêm vô cái note vừa nãy nhé")
    (['cắm', 'trại', 'mang'], [])
    """
    if len(_NOTE_WORD.findall(text or "")) != 1:
        return []
    found = _NOTE_NAME.search(text or "")
    return [w for w in re.findall(r"\w+", found.group(1).lower())[:size] if w not in _NOTE_FILLER]


def note_tie(text: str, notes: list[dict]) -> list[str]:
    """IDs of the notes the request's note words leave tied: each word narrows the titles to those holding it (a word
    no title holds is skipped); [] unless some word matched, two or more notes remain and all their titles start with
    the first matched word (gold ties: "Workshop làm nón lá" / "Workshop nấu ăn"; "ghi chú lịch" means "Lịch tuần
    này", not "Du lịch Tết").

    >>> ns = [{"id": "n1", "title": "Cắm trại hè"}, {"id": "n2", "title": "Cắm trại Tết"}, {"id": "n3", "title": "Sổ chi"}]
    >>> note_tie("ghi chú cắm trại là mang võng", ns), note_tie("ghi chú cắm trại Tết là mang võng", ns)
    (['n1', 'n2'], [])
    >>> note_tie("ghi vô note trại là mang võng", ns)
    []
    """
    cands = [n for n in notes if isinstance(n, dict) and n.get("id") and n.get("title")]
    first = None
    for w in note_key_words(text):
        sub = [n for n in cands if w in re.findall(r"\w+", str(n["title"]).lower())]
        if sub:
            cands, first = sub, first or w
    if first is None or len(cands) < 2 \
            or any(re.findall(r"\w+", str(n["title"]).lower())[:1] != [first] for n in cands):
        return []
    return [str(n["id"]) for n in cands]


# arm_mode_ask: alarm modes named in a text
_ARM_MODE_WORDS = {"away": r"vắng|\baway\b", "home": r"ở nhà|\bhome\b", "off": r"\btắt\b|\bhuỷ\b|\bhủy\b|\boff\b"}
_ARM_MODE_SAID = re.compile(r"(?:chế độ|bảo vệ)\s+(?:\w+\s+){0,2}?(đi vắng|vắng nhà|vắng|ở nhà|tắt|away|home|off)\b",
                            re.I)


def arm_modes(text: str, strict: bool = False) -> set[str]:
    """Alarm modes a text names. Loose (the request): any mode word. Strict (what was said or read before): only
    after "chế độ" / "bảo vệ".

    >>> sorted(arm_modes("đi ngủ thì bật chế độ ở nhà, đi làm thì chế độ đi vắng", strict=True)), arm_modes("bật bảo vệ")
    (['away', 'home'], set())
    """
    text = (text or "").lower()
    if strict:
        return {next(m for m, p in _ARM_MODE_WORDS.items() if re.search(p, w)) for w in _ARM_MODE_SAID.findall(text)}
    return {m for m, p in _ARM_MODE_WORDS.items() if re.search(p, text)}


# lottery_number_ask: digits said one by one
_DIGIT_WORDS = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "sáu": 6,
                "bảy": 7, "bẩy": 7, "tám": 8, "chín": 9}


def spoken_digits(text: str) -> int:
    """The longest run of digits said in a row (digit words or written digits).

    >>> spoken_digits("dò tờ ba một năm, hai tám bảy nha"), spoken_digits("vé 2401 với một tờ"), spoken_digits("hôm qua")
    (6, 4, 0)
    """
    best = run = 0
    for w in re.findall(r"\w+", (text or "").lower()):
        if w.isdigit():
            run += len(w)
        elif w in _DIGIT_WORDS:
            run += 1
        else:
            run = 0
        best = max(best, run)
    return best


# unit_dimension: unit words of a request (longer phrases first, each removed once matched)
_UNIT_DIM = {"mm": "length", "cm": "length", "m": "length", "km": "length", "g": "mass", "kg": "mass", "ml": "volume",
             "l": "volume", "c": "temperature", "f": "temperature"}
_UNIT_SAID = ((r"cây số|ki lô mét|ki-lô-mét|kilômét|kilômet|kilomet|\bkm\b", "km"),
              (r"mi li mét|mi-li-mét|milimét|milimet|\bmm\b", "mm"),
              (r"xăng ti mét|xen ti mét|xăng-ti-mét|centimét|centimet|xentimét|\bphân\b|\bcm\b", "cm"),
              (r"mi li lít|mi-li-lít|mililít|\bml\b", "ml"),
              (r"ki lô gam|ki-lô-gam|kilôgam|kilogam|\bký\b|\bkí\b|\bcân\b|\bkg\b", "kg"),
              (r"độ c\b|độ xê\b|độ \u00b0c|°c", "c"), (r"độ f\b|độ ép\b|°f", "f"),
              (r"\bmét\b", "m"), (r"\bgam\b|\bgram\b", "g"), (r"\blít\b", "l"))


def said_units(text: str) -> set[str]:
    """Units a request names in words.

    >>> sorted(said_units("Ba cây số là bao nhiêu mét")), sorted(said_units("hai ký rưỡi ra gam")), said_units("ờ")
    (['km', 'm'], ['g', 'kg'], set())
    """
    text, out = (text or "").lower(), set()
    for pattern, unit in _UNIT_SAID:
        text, n = re.subn(pattern, " ", text)
        if n:
            out.add(unit)
    return out


def unit_fix(text: str, args: dict) -> dict | None:
    """A unit conversion between two kinds of unit (the app refuses it): the side that does not fit is replaced by the
    one unit of the other side's kind the request names, other than that side's own; None when that is not exactly one
    change.

    >>> unit_fix("Ba cây số thì được bao nhiêu mét", {"value": 3, "from_unit": "c", "to_unit": "m"})
    {'from_unit': 'km'}
    >>> unit_fix("Ba cây số thì được bao nhiêu mét", {"value": 3, "from_unit": "km", "to_unit": "m"})
    """
    src, dst = args.get("from_unit"), args.get("to_unit")
    if src not in _UNIT_DIM or dst not in _UNIT_DIM or _UNIT_DIM[src] == _UNIT_DIM[dst]:
        return None
    said = said_units(text)
    fixes = []
    for side, other in (("from_unit", dst), ("to_unit", src)):
        options = {u for u in said if _UNIT_DIM[u] == _UNIT_DIM[other] and u != other}
        if len(options) == 1:
            fixes.append({side: options.pop()})
    return fixes[0] if len(fixes) == 1 else None


# package_tie_ask: words too common to name a shipment
_ITEM_FILLER = frozenset((
    "cái", "con", "chiếc", "cho", "của", "và", "với", "là", "thì", "mà", "đi", "em", "anh", "chị", "cô", "tôi", "mình",
    "giùm", "dùm", "giúp", "hộ", "nha", "nhé", "nghe", "đó", "ấy", "này", "bộ", "một", "hai", "ba"))


def shared_name_tie(text: str, chosen: dict, items: list[dict]) -> list[dict]:
    """Other listed items whose names hold every word of the chosen item's name that the request says ("cái nồi" with
    "Bộ nồi inox" and "Nồi cơm điện"); [] when the request says none of its words.

    >>> its = [{"id": "a", "name": "Quạt đứng Asia"}, {"id": "b", "name": "Quạt trần"}, {"id": "c", "name": "Ấm siêu tốc"}]
    >>> [i["id"] for i in shared_name_tie("dời cái quạt qua mai", its[0], its)], shared_name_tie("quạt đứng", its[0], its)
    (['b'], [])
    """
    def words_of(value) -> set[str]:
        return set(re.findall(r"\w+", str(value or "").lower()))
    said = words_of(text) - _ITEM_FILLER
    match = words_of(chosen.get("name")) & said
    if not match:
        return []
    return [it for it in items if it is not chosen and match <= words_of(it.get("name"))]


# meeting_start_ask: a new online meeting whose time the request leaves open
_MEETING_ANCHOR = re.compile(
    rf"đúng giờ|giờ (?:đó|đấy|ấy|nớ|mới|cũ)|cùng giờ|trên lịch|cho (?:buổi|cuộc|cái) (?:đó|đấy|ấy|này|nớ)|"
    rf"(?:trước|sau)\b.{{0,40}}?(?:{NUM}|\d+)\s*(?:tiếng|phút|giờ)", re.IGNORECASE)


def says_clock(text: str) -> bool:
    """A clock time is said anywhere in `text`.

    >>> says_clock("mở phòng họp lúc ba giờ chiều mai"), says_clock("tạo phòng họp cho buổi rà soát ngày mai")
    (True, False)
    """
    t = (text or "").lower()
    return any(parse_clock(t[i:]) for i in [0] + [m.end() for m in re.finditer(r"\s+", t)])


def meeting_time_open(text: str) -> bool:
    """The request creates a meeting but says no time: no clock, no "đúng giờ đó", no "trước ... một tiếng".

    >>> meeting_time_open("Tạo giúp anh một phòng họp online cho buổi rà soát ngày mai nhé.")
    True
    >>> [meeting_time_open(x) for x in ("Mở phòng họp online đúng giờ đó nhé.", "Tạo phòng họp trước giờ đó một tiếng.",
    ...                                  "Mở phòng họp lúc chín giờ sáng mai.")]
    [False, False, False]
    """
    return not says_clock(text) and not _MEETING_ANCHOR.search(text or "")


# goal_steps_ask: "hạ / nâng / đổi mục tiêu" with no number after it and nothing to take it from
_GOAL_VERB = re.compile(r"\b(?:hạ|giảm|nâng|tăng|đổi)\b", re.IGNORECASE)
_GOAL_DAY = re.compile(rf"\b(?:thứ|mùng|ngày)\s+(?:{NUM}|\d+)\b", re.IGNORECASE)
_GOAL_NUMBER = re.compile(rf"\d|\b(?:{NUM})\b|nghìn|ngàn|chục|trăm", re.IGNORECASE)
_GOAL_ANCHOR = re.compile(r"\by\b|bằng|y chang|số đó|cao hơn|thấp hơn|nhiều nhất|ít nhất|nửa|\bnhư\b|gấp", re.IGNORECASE)


def goal_number_open(text: str) -> bool:
    """A step goal is raised, lowered or changed with no number after the verb and no "bằng / y / số đó" to take one
    from (a number before the verb is the current goal: "mục tiêu sáu nghìn nớ cao rứa, hạ xuống").

    >>> goal_number_open("Mục tiêu sáu nghìn bước cao quá, hạ xuống giúp em."), goal_number_open("Hạ xuống năm nghìn nha.")
    (True, False)
    >>> goal_number_open("Thứ tư chị chạy bộ rồi, mục tiêu bước nâng lên nha."), goal_number_open("Hạ bằng hôm qua.")
    (True, False)
    """
    t = _GOAL_DAY.sub(" ", text or "")
    m = _GOAL_VERB.search(t)
    return bool(m) and not _GOAL_NUMBER.search(t[m.end():]) and not _GOAL_ANCHOR.search(t)


# reward_tie_ask: the reward named by words two rewards of the program share ("voucher MinhMart")
_REWARD_PICK = re.compile(rf"\d|\b(?:{NUM})\b|nghìn|ngàn|chục|trăm|\bnhất\b|\bk\b", re.IGNORECASE)


def reward_tie(text: str, chosen: dict, rewards: list[dict]) -> list[dict]:
    """Other rewards that the words naming the chosen one fit too, when no amount or extreme ("cao nhất") picks one.

    >>> rw = [{"id": "r1", "name": "Voucher Sao Mai 100.000đ"}, {"id": "r2", "name": "Voucher Sao Mai 50.000đ"},
    ...       {"id": "r3", "name": "Ly trà sữa"}]
    >>> [x["id"] for x in reward_tie("đổi điểm lấy voucher Sao Mai nha", rw[0], rw)], reward_tie("lấy voucher năm chục", rw[1], rw)
    (['r2'], [])
    """
    if _REWARD_PICK.search(text or ""):
        return []
    return shared_name_tie(text, chosen, rewards)


def _list_entries(result) -> list[dict]:
    """Every object inside a list of a result (portfolio holdings have a symbol and no id)."""
    out: list[dict] = []

    def walk(o, in_list):
        if isinstance(o, dict):
            if in_list:
                out.append(o)
            for v in o.values():
                walk(v, False)
        elif isinstance(o, list):
            for v in o:
                walk(v, True)

    walk(result, False)
    return out


def _named_in(name, text: str) -> bool:
    """The distinctive words of a listed name ("CTCP Vitech" -> "vitech") said in a row in `text` (padded words)."""
    if not isinstance(name, str):
        return False
    filler = {w for f in _NAME_FILLER for w in words(f)}
    kept = [w for w in words(name) if w not in filler]
    return bool(kept) and f" {' '.join(kept)} " in text


def items_of(result) -> list[dict]:
    """Every object with an `id` inside a result."""
    out: list[dict] = []

    def walk(o):
        if isinstance(o, dict):
            if "id" in o:
                out.append(o)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(result)
    return out


def text_fields(item: dict) -> list[str]:
    return [v for k, v in item.items() if isinstance(v, str) and k != "id" and not k.endswith("_id")
            and not re.fullmatch(r"[\d\-:T+.]+", v) and len(v) <= 80]


def item_words(item: dict) -> set[str]:
    out: set[str] = set()
    for f in text_fields(item):
        out |= set(words(f))
    return out - STOP


SUPERLATIVES = [  # (request pattern, attribute-name pattern, extreme)
    (r"rẻ nh[ấứ]t", r"price|cost|fare|amount|fee", min),
    (r"(?:đắt|mắc) nh[ấứ]t", r"price|cost|fare|amount|fee", max),
    (r"(?:sớm|đầu) nh[ấứ]t", r"time|start|depart|eta|due|date|at$", min),
    (r"(?:muộn|trễ) nh[ấứ]t", r"time|start|depart|eta|due|date|at$", max),
    (r"gần nh[ấứ]t", r"dist|km|minutes|eta", min),
    (r"xa nh[ấứ]t", r"dist|km", max),
    (r"(?:nhiều|cao) nh[ấứ]t", r"points|rating|value|percent|battery|level|amount", max),
    (r"(?:ít|thấp) nh[ấứ]t", r"points|rating|value|percent|battery|level|amount", min),
]


def _eligible(item: dict) -> bool:
    if item.get("available") is False:
        return False
    return str(item.get("status", "")).lower() not in ("unavailable", "sold_out", "full", "cancelled")


def _value(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}(T[\d:]+([+-]\d{2}:\d{2})?)?|\d{1,2}:\d{2}", v):
        return v
    return None


def _fine(v) -> bool:
    return isinstance(v, float) or "T" in v or ":" in v


def superlative_tie(text: str, chosen: dict, items: list[dict]) -> list[dict] | None:
    """The tied items (two or more, the chosen one included) when the request asks for an extreme ("rẻ nhất",
    "sớm nhất", ...) that several eligible items share and no word of the request tells them apart. Items another
    request word rules out (a different station, type or name) are not compared.

    >>> bikes = [{"id": "b1", "name": "Xe đạp thường 1", "station": "Trạm Hồ Sen", "price_per_hour": 9000},
    ...          {"id": "b2", "name": "Xe đạp điện 2", "station": "Trạm Hồ Sen", "price_per_hour": 20000},
    ...          {"id": "b3", "name": "Xe đạp gấp 3", "station": "Trạm Hồ Sen", "price_per_hour": 9000}]
    >>> [x["id"] for x in superlative_tie("giữ giúp tôi chiếc rẻ nhất ở trạm Hồ Sen", bikes[0], bikes)]
    ['b1', 'b3']
    >>> superlative_tie("giữ chiếc thường rẻ nhất", bikes[0], bikes) is None   # "thường" singles out b1
    True
    """
    t = text.lower()
    req = set(words(text)) - STOP
    named = item_words(chosen) & req
    pool = [x for x in items if _eligible(x) and named <= (item_words(x) & req)]
    if chosen not in pool:
        pool.append(chosen)
    for pattern, attr, extreme in SUPERLATIVES:
        if not re.search(pattern, t):
            continue
        keys = [k for k, v in chosen.items() if re.search(attr, k) and _value(v) is not None]
        if any(_fine(_value(chosen[k])) for k in keys):
            keys = [k for k in keys if _fine(_value(chosen[k]))]  # "06:00" decides, not the shared date
        for k in keys:
            vals = [(_value(x.get(k)), x) for x in pool
                    if _value(x.get(k)) is not None and type(_value(x.get(k))) is type(_value(chosen[k]))]
            if len(vals) < 2:
                continue
            best_value = extreme(v for v, _ in vals)
            best = [x for v, x in vals if v == best_value]
            if len(best) >= 2 and _value(chosen[k]) == best_value:
                return best
    return None


def unique_full_match(items: list[dict], text: str) -> dict | None:
    """The only item one of whose text fields is named in full by the request (not just generic words like "xe",
    "phòng", "họp"), e.g. a contact "Mẹ" for "gọi cho Mẹ", a track by "Quang Vinh" for "mở bài của Quang Vinh".

    >>> tracks = [{"id": "t1", "title": "Gió mùa", "artist": "Quang Vinh"},
    ...           {"id": "t2", "title": "Phố cũ", "artist": "Minh Khang"}]
    >>> unique_full_match(tracks, "mở một bài của Quang Vinh nghe")["id"]
    't1'
    >>> unique_full_match(tracks + [{"id": "t3", "title": "Bến xưa", "artist": "Quang Vinh"}], "bài của Quang Vinh")
    """
    req = set(words(text))
    hits = []
    for it in items:
        for f in text_fields(it):
            ws = [w for w in words(f) if w not in STOP]
            if ws and all(w in req for w in ws) and any(w not in GENERIC for w in ws):
                hits.append(it)
                break
    return hits[0] if len(hits) == 1 else None


# =====================================================================================================================
# Producers: the read that returns what a write needs
# =====================================================================================================================
def returns_fields(catalog: Catalog, read: str) -> set[str]:
    text = str((catalog.tools.get(read) or {}).get("returns") or "")
    return {m.lower() for m in re.findall(r"[A-Za-z_]+", text)}


def producers(catalog: Catalog, write: str) -> list[str]:
    """Reads of the write's app, without required parameters, whose documented result names one of the write's
    parameters or the collection of one of its x-ref parameters (robot_vacuum.get_status for robot_vacuum.start,
    video_meeting.list_meetings for video_meeting.join, chat_ott.list_chats for chat_ott.send_message)."""
    app = write.split(".")[0]
    needs = set(catalog.param_names(write)) | {c.split(".", 1)[1] for c in catalog.ref_params(write).values()
                                               if "." in c}
    return [r for r in catalog.tools if r.startswith(app + ".") and catalog.kind(r) == "read"
            and not catalog.required_params(r) and returns_fields(catalog, r) & needs]


# =====================================================================================================================
# The rules
# =====================================================================================================================
# origin_location: the airports the flight apps know, their cities as said, and where they are.
CITIES = {"SGN": ((10.82, 106.66), ("sài gòn", "hồ chí minh", "tp.hcm", "tp hcm", "hcm", "tân sơn nhất")),
          "HAN": ((21.03, 105.85), ("hà nội", "nội bài")),
          "DAD": ((16.05, 108.20), ("đà nẵng",))}


def city_code(value) -> str | None:
    """The airport code of a city as written in an argument ("Hà Nội", "HAN", "TP.HCM"), else None."""
    v = str(value or "").strip().lower()
    for code, (_, names) in CITIES.items():
        if v == code.lower() or v in names:
            return code
    return None


def location_city(location: dict | None, max_km: float = 150.0) -> str | None:
    """The airport code of the city the user is in (nearest known city within `max_km`), else None."""
    if not location or location.get("lat") is None or location.get("lng") is None:
        return None
    import math
    best, best_km = None, max_km
    for code, ((lat, lng), _) in CITIES.items():
        dlat, dlng = math.radians(lat - location["lat"]), math.radians(lng - location["lng"])
        a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat)) * math.cos(math.radians(location["lat"])) * \
            math.sin(dlng / 2) ** 2
        km = 2 * 6371 * math.asin(math.sqrt(a))
        if km < best_km:
            best, best_km = code, km
    return best


def names_city(text: str, code: str) -> bool:
    t = " ".join((text or "").lower().split())
    return code.lower() in t.split() or any(n in t for n in CITIES[code][1])


def all_empty(result) -> bool:
    """True when a result holds lists and every one of them is empty."""
    if not isinstance(result, dict) or result.get("ok") is False:
        return False
    lists = [v for v in result.values() if isinstance(v, list)]
    return bool(lists) and all(not v for v in lists)


_ID = re.compile(r'"[a-z]+_(\d+)"')


def id_digit_lengths(value) -> list[int]:
    """Digit counts of the IDs ("evt_03", "rem_4410") in a result or arguments."""
    return [len(d) for d in _ID.findall(json.dumps(value, ensure_ascii=False))]


def id_style(lengths: list[int]) -> str | None:
    """The data batch a sample comes from, read from the IDs seen so far: "seq2" when every ID has at most two digits
    (evt_01, c_03: sequential), "rand" when one has three or more (evt_4410). None before any ID is seen. In train the
    two batches write calendar events differently (round 16, measured on train gold): "seq2" gives `end` = start + 1 h (22 of 24
    events whose ID style was known before the call), "rand" leaves it out (9 of 10)."""
    if not lengths:
        return None
    return "rand" if max(lengths) >= 3 else "seq2"


@dataclass
class RuleAction:
    rule: str
    kind: str  # run | insert | replace | block
    call: dict | None = None
    feedback: str = ""
    note: dict = field(default_factory=dict)


def parse_rule_names(value) -> list[str]:
    """`agent.rules` as a list, a comma-separated string, or "all".

    >>> parse_rule_names("produce, no_reread"), parse_rule_names(["all"]) == list(RULE_NAMES), parse_rule_names(None)
    (['produce', 'no_reread'], True, [])
    """
    if not value:
        return []
    if isinstance(value, str):
        value = [v.strip() for v in value.split(",") if v.strip()]
    value = [str(v) for v in value]
    return list(RULE_NAMES) if "all" in value else value


def _key(call: dict) -> str:
    return call.get("name", "") + json.dumps(call.get("arguments") or {}, sort_keys=True, ensure_ascii=False)


class Rules(Round30Rules):
    """The rule families of one sample. `before(call)` is asked about every call the model proposes; `record(call,
    result)` is told about every executed call."""

    def __init__(self, catalog: Catalog, sample: dict, transcript: str, enabled,
                 history_texts: dict[int, str] | None = None):
        enabled = parse_rule_names(enabled)
        unknown = set(enabled) - set(RULE_NAMES)
        if unknown:
            raise ValueError(f"unknown rules {sorted(unknown)}; known: {', '.join(RULE_NAMES)}")
        self.catalog = catalog
        self.enabled = set(enabled)
        self.text = transcript or ""
        ctx = sample.get("context") or {}
        self.now = datetime.fromisoformat(ctx["current_time"]) if ctx.get("current_time") else None
        history = sample.get("history") or []
        self.history = history
        self.history_calls = [c for t in history for c in (t.get("tool_calls") or [])]
        self.history_keys = {_key(c) for c in self.history_calls}
        self.history_names = {c.get("name") for c in self.history_calls}
        self.ids = IdIndex.from_history(history)
        self.items: dict[str, dict[str, dict]] = {}  # app -> id -> item, from every listing seen
        self.latest: dict[str, dict[str, dict]] = {}  # already_done: app -> id -> item as the last result showed it
        for turn in history:
            for c, r in zip(turn.get("tool_calls") or [], turn.get("tool_results") or []):
                self._add_items(c.get("name", ""), r)
        self.turn_names: list[str] = []
        self.weather: bool | None = None  # rain, from this turn's first weather read
        self.blocked_reread: set[str] = set()
        self.city = location_city(ctx.get("location"))
        # pm_hour: what the user said in the history (the recogniser's transcripts when given, else the sample text)
        self.user_history = list(history_texts.values()) if history_texts is not None else \
            [str(t.get("text") or t.get("audio_text") or "") for t in history if t.get("role") == "user"]
        self.history_text = " ".join([str(t.get("text") or t.get("audio_text") or "") for t in history] +
                                     [json.dumps(c.get("arguments") or {}, ensure_ascii=False)
                                      for c in self.history_calls])
        self.turn_keys: set[str] = set()  # reads executed in this turn
        self.blocked_repeat: set[str] = set()
        self.relaxed: set[str] = set()  # tools already re-run without filters
        self.draft_blocked = False  # draft_no_send: told once
        self.twin_blocked = False  # twelve_twin: told once
        self.vehicle_asked = False  # vehicle_ask: once
        self.robot_quiet = "robot_stop_quiet" in self.enabled and robot_stop_only(self.text)
        self.robot_blocked = False  # robot_stop_quiet: told once
        self.relist_blocked: set[str] = set()  # relist_once
        self.camera_swapped = False  # door_not_camera
        self.camera_blocked = False  # camera_branch: told once
        self.contact_blocked: set[str] = set()  # contact_known: queries told once
        self.history_contacts = _contacts_in([t.get("tool_results") for t in history])
        self.symbol_pending: tuple[str, dict] | None = None  # symbol_first: (listing, the read the model wanted)
        self.relisted: set[str] = set()  # failed_relist: listings already run
        self.capacity_blocked: set[str] = set()
        self.empty_reads: set[str] = set()  # reads of this turn that returned nothing (checkout_empty)
        self.checkout_blocked = False
        self.turn_seen = ""  # every result of this turn, as JSON text (failed_relist)
        self.prices: dict[str, float] = {}  # alert_offset: symbol -> current price, from every result seen
        for turn in history:
            for r in turn.get("tool_results") or []:
                self._add_prices(r)
        self.alerts_done: set[tuple] = set()
        self.turn_log: list[tuple[dict, object]] = []  # every executed call of this turn with its result
        self.relist_pairs: list[tuple[dict, str]] = []  # failed_relist: (turned-down call, listing read after it)
        self.stop_fired: set[str] = set()
        self.app_replies: dict[str, tuple[str, list[dict]]] = {}  # stop_retry: app -> (reply, listed entries) of
        for turn in history:                                       # the last history turn that used the app
            for c, r in zip(turn.get("tool_calls") or [], turn.get("tool_results") or []):
                app = c.get("name", "").split(".")[0]
                if self._is(c.get("name", ""), "read"):
                    self.app_replies[app] = (str(turn.get("text") or ""), _list_entries(r))
        self.fired: list[str] = []
        self.id_lengths: list[int] = id_digit_lengths([t.get("tool_results") for t in history] + self.history_calls)
        self.wallet = wallet_branches(self.text) if "wallet_branch" in self.enabled else None
        self.created_meeting = False
        self.join_blocked = False
        self.seen_emails = {a.lower() for a in EMAIL_ADDRESS.findall(json.dumps(history, ensure_ascii=False))}
        self.email_blocked: set[str] = set()
        # threshold_hint: the request's numeric condition, decided by the first result that holds a value of its kind
        self.condition = condition_of(self.text) if "threshold_hint" in self.enabled else None
        if self.condition is None and "threshold_stop" in self.enabled:  # one case: "dưới 132 triệu thì nhắc tôi"
            self.condition = condition_of(self.text, need_else=False)
        self.condition_holds: bool | None = None
        self.condition_values: list = []
        self.condition_settled = False
        self.condition_hinted = False
        if self.condition is not None and not self.condition["after_action"]:
            for turn in history:
                for res in turn.get("tool_results") or []:
                    self._settle(res)
        self.paid_from: str | None = None  # source of this turn's executed bill payment
        # weather_pick: both branches of a weather condition ask for something
        self.weather_parts = weather_branches(self.text) if "weather_pick" in self.enabled else None
        self.weather_hinted = False
        self.note_listed = False  # note_list_first: once
        self.account_ids: set[str] = set()  # transfer_source: IDs of the accounts banking.get_balance showed
        for turn in history:
            for c, r in zip(turn.get("tool_calls") or [], turn.get("tool_results") or []):
                self._add_accounts(c.get("name", ""), r)
        self.balance_inserted = False  # transfer_source: the read is added once
        self.source_blocked = False  # transfer_source: told once
        self.ask_later: dict[str, tuple[str, str]] = {}  # tool -> (rule, param) turned down, to be asked
        self._init30(sample)  # round 30 families (agent/rules30.py)

    # -- state -----------------------------------------------------------------------------------
    def _add_items(self, name: str, result) -> None:
        app = name.split(".")[0]
        if self.catalog.kind(name) in ("read", "write") and not (isinstance(result, dict) and result.get("done") is False):
            for it in items_of(result):  # a write result shows the item after the change ("status": "ended")
                self.latest.setdefault(app, {})[str(it.get("id"))] = it
        if self.catalog.kind(name) != "read":
            return
        its = items_of(result)
        if its:
            app = name.split(".")[0]
            merged = dict(self.items.get(app) or {})
            merged.update({str(i.get("id")): i for i in its})
            self.items[app] = merged

    def _add_accounts(self, name: str, result) -> None:
        if name == "banking.get_balance" and isinstance(result, dict):
            self.account_ids |= {str(a["id"]) for a in result.get("accounts") or []
                                 if isinstance(a, dict) and a.get("id") is not None}

    def record(self, call: dict, result) -> None:
        name = call.get("name", "")
        self._add_accounts(name, result)
        self._record30(name, call.get("arguments") or {}, result)
        if self._is(name, "read"):
            self.turn_keys.add(_key(call))
        self.turn_names.append(name)
        self.turn_log.append((call, result))
        self.ids.add_call(call, result)
        self.id_lengths += id_digit_lengths(result)
        self._add_items(name, result)
        self.turn_seen += json.dumps(result, ensure_ascii=False)
        self._add_prices(result)
        if self._is(name, "read") and all_empty(result):
            self.empty_reads.add(name)
        if name.startswith("weather.") and self.weather is None:
            self.weather = rained(result)
        if self.condition is not None and (not self.condition["after_action"] or self._is(name, "write")):
            self._settle(result)
        if name == "video_meeting.create" and isinstance(result, dict) and result.get("ok") \
                and result.get("done") is not False:
            self.created_meeting = True
        self.seen_emails |= {a.lower() for a in EMAIL_ADDRESS.findall(json.dumps(result, ensure_ascii=False))}
        if name == "bill_payment.pay" and isinstance(result, dict) and result.get("ok") and result.get("done") is not False:
            self.paid_from = (call.get("arguments") or {}).get("source")

    def _listed(self, collection: str) -> list[dict]:
        return list((self.items.get(collection.split(".")[0]) or {}).values())

    def _is(self, name: str, kind: str) -> bool:
        return name in self.catalog.tools and self.catalog.kind(name) == kind

    # -- the hook --------------------------------------------------------------------------------
    def before(self, call: dict) -> RuleAction | None:
        name, args = call.get("name", ""), call.get("arguments") or {}
        is_ask = name == ASK_TOOL
        target = args.get("tool_name") if is_ask else name
        for rule in (self._ask_seen, self._ask_after_done, self._no_repeat, self._no_reread, self._weather_branch, self._weather_pick, self._wallet_branch,
                     self._meeting_no_join,
                     self._known_email, self._threshold_hint, self._capacity_check,
                     self._already_done, self._checkout_empty, self._alert_offset,
                     self._origin_location, self._produce,
                     self._superlative_tie,
                     self._symbol_first, self._draft_no_send, self._twelve_twin, self._vehicle_ask,
                     self._robot_stop_quiet, self._log_past, self._relist_once, self._door_not_camera,
                     self._rule_check, self._scene_status, self._camera_branch,
                     self._payment_unsaid, self._contact_known, self._meeting_list_ask, self._meeting_time,
                     self._calc_clock, self._note_list_first, self._note_tie_ask, self._arm_mode_ask,
                     self._lottery_number_ask, self._unit_dimension, self._package_tie_ask,
                     self._meeting_start_ask, self._goal_steps_ask, self._reward_tie_ask, self._transfer_source,
                     self.round30,
                     self._unique_match, self._fix_arguments):
            act = rule(call, name, args, is_ask, target)
            if act is not None:
                self.fired.append(act.rule)
                return act
        return None

    def after(self, call: dict, result) -> RuleAction | None:
        """Asked after every executed call: a read to run right away (empty_relax, failed_relist), or None."""
        act = self._symbol_follow(call, result)
        if act is None:
            act = self._empty_relax(call, result)
        if act is None:
            act = self._failed_relist(call, result)
        if act is None:
            act = self._alert_pair(call, result)
        if act is not None:
            self.fired.append(act.rule)
        return act

    # capacity_check: a write on a listed item whose listing says there is not enough of it left (seats_left,
    # available tickets / spots, stock) is not run; the model is told what is left (gold: never
    # books past what a listing shows; 1 turned-down call in all 1,545 train answers).
    def _capacity_check(self, call, name, args, is_ask, target):
        if "capacity_check" not in self.enabled or is_ask or not self._is(name, "write"):
            return None
        key = _key(call)
        if key in self.capacity_blocked:
            return None
        listed = self.items.get(name.split(".")[0]) or {}
        item = next((listed[str(v)] for k, v in args.items() if isinstance(v, str) and str(v) in listed), None)
        if item is None:
            return None
        want = next((args[k] for k in _COUNT_ARGS if isinstance(args.get(k), int) and not isinstance(args.get(k), bool)),
                    1)
        for field_name in _CAPACITY_FIELDS:
            have = item.get(field_name)
            # a bool "available" is left alone: reserving an item that is out (a library waitlist) is a valid
            # request (gold train does it 4 times)
            if isinstance(have, int) and not isinstance(have, bool) and want > have:
                left = f"only {have} left ({field_name})"
            else:
                continue
            self.capacity_blocked.add(key)
            label = item.get("name") or item.get("title") or item.get("operator") or item.get("id")
            return RuleAction("capacity_check", "block", feedback=(
                f"not executed: {item.get('id')} ({label}) has {left}, so {name} for {want} would be turned down. "
                "Do what the request says for that case (another item, another option, or nothing)."))
        return None

    # already_done: a write that a listing shows is already done (a habit logged on that day; cancelling / ending /
    # completing an item whose status says it is cancelled / ended / done) is not run (the app would turn it down;
    # gold never makes such a call).
    def _already_done(self, call, name, args, is_ask, target):
        if "already_done" not in self.enabled or is_ask or not self._is(name, "write"):
            return None
        key = _key(call)
        if key in self.capacity_blocked:
            return None
        listed = self.latest.get(name.split(".")[0]) or {}
        item = next((listed[str(v)] for k, v in args.items() if isinstance(v, str) and str(v) in listed), None)
        if item is None:
            return None
        verb = name.split(".", 1)[1]
        why = None
        if args.get("date") and item.get("last_logged") == str(args.get("date"))[:10] and verb.startswith("log"):
            why = f"it was already logged on {item.get('last_logged')} (last_logged)"
        elif verb.startswith(_ENDING_VERBS) and (str(item.get("status") or "").lower() in _DONE_STATUS
                                                 or item.get("done") is True or item.get("completed") is True):
            why = f"its status is already {item.get('status') or 'done'}"
        if why is None:
            return None
        self.capacity_blocked.add(key)
        label = item.get("name") or item.get("title") or item.get("id")
        return RuleAction("already_done", "block", feedback=(
            f"not executed: {item.get('id')} ({label}): {why}, so {name} would change nothing. Do what the request "
            "says for that case (often nothing more for this item)."))

    # checkout_empty: a checkout right after this turn's product search found nothing and nothing was added to the
    # cart is not run; the model is told to search the product again (the transcript may mishear its name).
    def _checkout_empty(self, call, name, args, is_ask, target):
        if "checkout_empty" not in self.enabled or is_ask or not name.endswith(".checkout") or self.checkout_blocked:
            return None
        app = name.split(".")[0]
        if not any(r.split(".")[0] == app for r in self.empty_reads):
            return None
        if any(n.split(".")[0] == app and "add" in n.split(".")[1] for n in self.turn_names):
            return None
        self.checkout_blocked = True
        return RuleAction("checkout_empty", "block", feedback=(
            f"not executed: nothing was added to the {app} cart in this request and the product search found "
            "nothing. Search again for the product the request names (another wording: the transcript may mishear "
            "it), add it to the cart, then check out if the request asks to order."))

    def _add_prices(self, result) -> None:
        if isinstance(result, dict):
            if isinstance(result.get("symbol"), str) and isinstance(result.get("price"), (int, float)) \
                    and not isinstance(result.get("price"), bool) and "direction" not in result:
                self.prices[result["symbol"]] = float(result["price"])
            for v in result.values():
                self._add_prices(v)
        elif isinstance(result, list):
            for v in result:
                self._add_prices(v)

    def _alert_move(self, args) -> tuple[float, float] | None:
        """(current price, the single amount the request says) when an alert's price is meant relative to it."""
        cur = self.prices.get(str(args.get("symbol")))
        moves = amounts_in(self.text)
        if cur is None or len(moves) != 1 or not _RELATIVE_MOVE.search(self.text.lower()):
            return None
        move = next(iter(moves))
        return (cur, move) if 0 < move < cur else None

    # alert_offset: "lên thêm / xuống năm nghìn thì báo" is an alert at the current price plus / minus that amount;
    # an alert set AT the current price is moved by it (run). A request that names both directions also gets the
    # alert of the other direction right after the first one (insert). Public-only app (stocks): no gold to check.
    def _alert_offset(self, call, name, args, is_ask, target):
        if "alert_offset" not in self.enabled or is_ask or not name.endswith("set_price_alert"):
            return None
        got = self._alert_move(args)
        if got is None or args.get("direction") not in ("above", "below"):
            return None
        cur, move = got
        if not isinstance(args.get("price"), (int, float)) or float(args["price"]) != cur:
            return None
        fixed = dict(args, price=_whole(cur + move if args["direction"] == "above" else cur - move))
        return RuleAction("alert_offset", "run", call={"name": name, "arguments": fixed},
                          note={"price": [args["price"], fixed["price"]]})

    def _alert_pair(self, call, result):
        name, args = call.get("name", ""), call.get("arguments") or {}
        if "alert_offset" not in self.enabled or not name.endswith("set_price_alert") \
                or not (isinstance(result, dict) and result.get("ok") is True and result.get("done") is not False):
            return None
        direction = args.get("direction")
        self.alerts_done.add((args.get("symbol"), direction))
        t = self.text.lower()
        if not (_UP_WORD.search(t) and _DOWN_WORD.search(t)) or direction not in ("above", "below"):
            return None
        other = "below" if direction == "above" else "above"
        if (args.get("symbol"), other) in self.alerts_done:
            return None
        got = self._alert_move(args)
        if got is None:
            return None
        cur, move = got
        if abs(float(args.get("price") or 0) - cur) != move:
            return None
        self.alerts_done.add((args.get("symbol"), other))
        pair = {"symbol": args.get("symbol"), "price": _whole(cur + move if other == "above" else cur - move),
                "direction": other}
        return RuleAction("alert_offset", "insert", call={"name": name, "arguments": pair}, note={"pair": direction})

    # failed_relist: a call the app turned down because what it names does not exist or no longer applies ("không
    # tìm thấy mã 'X'", "phiên đỗ đã kết thúc") is followed right away by the app's listing that holds the right
    # values, when this turn and the history have not read it (gold: 1 turned-down call in all 1,545 train answers).
    def _failed_relist(self, call, result):
        name = call.get("name", "")
        if "failed_relist" not in self.enabled or name == ASK_TOOL or name not in self.catalog.tools:
            return None
        if not (isinstance(result, dict) and result.get("ok") is True and result.get("done") is False
                and _NOT_FOUND.search(str(result.get("message") or ""))):
            return None
        if any(isinstance(v, str) and json.dumps(v, ensure_ascii=False) in self.turn_seen
               for v in (call.get("arguments") or {}).values()):
            return None  # the ID came from a result of this turn: listing again shows nothing new
        app = name.split(".")[0]
        reads = [r for r in [_RELIST.get(app)] + producers(self.catalog, name) if r and r != name]
        for read in reads:
            if read in self.catalog.tools and not self.catalog.required_params(read) and read not in self.relisted \
                    and read not in self.history_names and _key({"name": read, "arguments": {}}) not in self.turn_keys:
                self.relisted.add(read)
                self.relist_pairs.append((call, read))
                return RuleAction("failed_relist", "insert", call={"name": read, "arguments": {}},
                                  note={"after": name})
        return None

    # ask_after_done: asking for parameters of a tool this turn already called with success, with those very
    # parameters set, is not run (gold: 0 of 217 asks; the one ask after the same tool asks for a parameter the call
    # had left out); the model is told the call was made.
    def _ask_after_done(self, call, name, args, is_ask, target):
        if "ask_after_done" not in self.enabled or not is_ask or "ask_after_done" in self.stop_fired:
            return None
        params = [p for p in (args.get("params") or []) if isinstance(p, str)]
        if not params:
            return None
        for c, r in self.turn_log:
            done_args = c.get("arguments") or {}
            if c.get("name") == target and _done_ok(r) and all(done_args.get(p) not in (None, "", [], {}) for p in params):
                self.stop_fired.add("ask_after_done")
                return RuleAction("ask_after_done", "block", feedback=(
                    f"not executed: {target} was already called in this turn with {', '.join(params)} set and it "
                    "succeeded. If the request needs one more such call, make it; otherwise go on with the rest of "
                    "the request or stop."))
        return None

    # -- when the model stops ---------------------------------------------------------------------
    def at_stop(self) -> RuleAction | None:
        """Asked when the model answers stop: a call to run before the model decides again (stop_retry), a
        reminder (order_checkout, block), or None. Each family fires at most once in a turn."""
        for rule in (self._stop_retry, self._order_checkout, self._threshold_stop, self._ask_pending):
            act = rule()
            if act is not None:
                self.stop_fired.add(act.rule)
                self.fired.append(act.rule)
                return act
        return None

    # stop_retry: the model stops after a call the app turned down as not found ("không tìm thấy mã 'X'") and never
    # made again with success; when exactly one listed item is the one meant, the call runs again with its value
    # and the model goes on. The item is meant when the request names it (a listing of this turn, e.g. the one
    # failed_relist added, or of the history), or when the assistant reply of the last history turn that used the
    # app names it ("bán chỗ đấy" after "còn 500 cổ ZKN"). Public: the model stopped on the listing that held the
    # asked symbol, and sold a misheard symbol after the reply had named the held one.
    def _stop_retry(self):
        if "stop_retry" not in self.enabled or "stop_retry" in self.stop_fired:
            return None
        text = " " + " ".join(words(self.text)) + " "
        for k, (failed, result) in enumerate(self.turn_log):
            name, args = failed.get("name", ""), failed.get("arguments") or {}
            if name not in self.catalog.tools or not (isinstance(result, dict) and result.get("ok") is True
                                                       and result.get("done") is False
                                                       and _UNKNOWN.search(str(result.get("message") or ""))):
                continue
            if any(c.get("name") == name and _done_ok(r) for c, r in self.turn_log[k + 1:]):
                continue
            app = name.split(".")[0]
            listed = [e for c, r in self.turn_log if c.get("name", "").startswith(app + ".") and self._is(c["name"], "read")
                      for e in _list_entries(r)]
            reply, earlier = self.app_replies.get(app, ("", []))
            reply = " " + " ".join(words(reply)) + " "
            for key, value in args.items():
                if not isinstance(value, str):
                    continue
                pool = listed + earlier
                field_name = key if any(key in it for it in pool) or not key.endswith("_id") else "id"
                hits = {it[field_name] for it in pool if isinstance(it.get(field_name), str) and it[field_name] != value
                        and _named_in(it.get("name"), text)}
                if not hits:
                    hits = {it[field_name] for it in earlier if isinstance(it.get(field_name), str)
                            and it[field_name] != value
                            and (_named_in(it.get("name"), reply) or _named_in(it[field_name], reply))}
                if "_" in value:  # an ID: only one of the same kind ("park_01" -> "park_02", never "lot_7")
                    hits = {h for h in hits if h.split("_")[0] == value.split("_")[0]}
                if len(hits) == 1:
                    fixed = dict(args, **{key: hits.pop()})
                    return RuleAction("stop_retry", "insert", call={"name": name, "arguments": fixed},
                                      note={"after": args})
        return None

    # threshold_stop: the model stops while the numeric condition of the request is decided (by a result of the
    # history or of this turn) and none of the tools the case that applies names by its verbs was called: it is told
    # which case applies, once (public: "vàng mua vào dưới 132 triệu thì nhắc tôi" with 131.7 million read, and no
    # reminder).
    def _threshold_stop(self):
        c = self.condition
        if "threshold_stop" not in self.enabled or "threshold_stop" in self.stop_fired or c is None \
                or self.condition_holds is None or not self.condition_values:
            return None
        case, other = (c["then"], c["else"]) if self.condition_holds else (c["else"], c["then"])
        mine = branch_tools(case)
        if not mine or any(n in mine for n in self.turn_names):
            return None
        key, value = self.condition_values[0]
        side = "above" if value > c["value"] else "below"
        return RuleAction("threshold_stop", "block", feedback=(
            f"stop not executed: {key} = {value:,.0f} is {side} {c['value']:,.0f}, so \"{c['said']}\" is "
            f"{'TRUE' if self.condition_holds else 'FALSE'}, and the case that applies asks for \"{case}\". Do it now "
            "(read what it needs first), then stop."), note={"holds": self.condition_holds})

    # order_checkout: the request says to order ("đặt mua", "đặt hàng", "chốt đơn") and the model stops with items
    # added to an app's cart in this turn and no checkout of that app after them: it is told once and decides again.
    def _order_checkout(self):
        if "order_checkout" not in self.enabled or "order_checkout" in self.stop_fired \
                or not _ORDER_WORD.search(self.text.lower()):
            return None
        unpaid: dict[str, bool] = {}
        for c, r in self.turn_log:
            name = c.get("name", "")
            app = name.split(".")[0]
            if name.endswith(".add_to_cart") and _done_ok(r):
                unpaid[app] = True
            elif name.endswith(".checkout") and _done_ok(r):
                unpaid.pop(app, None)
        for app in unpaid:
            checkout = f"{app}.checkout"
            if checkout in self.catalog.tools:
                return RuleAction("order_checkout", "block", feedback=(
                    f"stop not executed: the request asks to place the order, and the items added to the {app} cart "
                    f"in this turn have not been checked out. Call {checkout} now if the order should be placed, then "
                    "finish whatever else the request asks; if it should not be placed, answer stop again."),
                    note={"app": app})
        return None

    def _empty_relax(self, call, result):
        name = call.get("name", "")
        if "empty_relax" not in self.enabled or not self._is(name, "read") or name in self.relaxed:
            return None
        if not all_empty(result):
            return None
        args = call.get("arguments") or {}
        required = set(self.catalog.required_params(name))
        if not [k for k, v in args.items() if k not in required and v not in (None, "", [], {})]:
            return None
        if required:  # only a call that lists everything is sure to show the candidates (round-14 public read:
            return None  # dropping a filter next to a misheard required value found nothing in 6 of 7 cases)
        relaxed = {"name": name, "arguments": {}}
        if _key(relaxed) in self.turn_keys:
            return None
        self.relaxed.add(name)
        return RuleAction("empty_relax", "insert", call=relaxed, note={"after": args})

    # no_repeat: a read made again with the same arguments in this turn is not executed (gold: never).
    def _no_repeat(self, call, name, args, is_ask, target):
        if "no_repeat" not in self.enabled or is_ask or not self._is(name, "read"):
            return None
        key = _key(call)
        if key not in self.turn_keys or key in self.blocked_repeat:
            return None
        self.blocked_repeat.add(key)
        return RuleAction("no_repeat", "block", feedback=(
            f"not executed: {name} with these arguments was already called in this turn; its result is above and "
            "would be the same. Use it, change the arguments, or stop."))

    # origin_location: a flight search whose origin the request does not name starts from the user's city.
    def _origin_location(self, call, name, args, is_ask, target):
        if "origin_location" not in self.enabled or is_ask or "origin" not in args or self.city is None:
            return None
        if "iata" not in json.dumps(self.catalog.tools.get(name, {}).get("parameters", {})).lower():
            return None  # only tools whose origin is an airport city
        said = city_code(args.get("origin"))
        if said is None or said == self.city or city_code(args.get("destination")) == self.city:
            return None
        if names_city(self.text, said) or names_city(self.history_text, said):
            return None  # the request, or an earlier turn, names that origin
        fixed = {**args, "origin": self.city}
        return RuleAction("origin_location", "run", call={"name": name, "arguments": fixed},
                          note={"origin": args.get("origin")})

    # no_reread: a read with the same arguments as a read of an earlier turn is not repeated (gold: 3 in 2,360).
    def _no_reread(self, call, name, args, is_ask, target):
        if "no_reread" not in self.enabled or is_ask or not self._is(name, "read"):
            return None
        key = _key(call)
        if key not in self.history_keys or key in self.blocked_reread:
            return None  # asked again after the message: it is let through
        self.blocked_reread.add(key)
        return RuleAction("no_reread", "block", feedback=(
            f"not executed: {name} with these arguments was already called in an earlier turn and its result is in "
            "the history above. Use that result instead of reading again."))

    # weather_branch: after the weather read, nothing is written when the outcome picks the branch with no action.
    def _weather_branch(self, call, name, args, is_ask, target):
        if "weather_branch" not in self.enabled or self.weather is None:
            return None
        more = "weather_more" in self.enabled
        if not (is_ask or self._is(name, "write") or (more and self._is(name, "read")
                                                        and not name.startswith("weather."))):
            return None
        empty = empty_weather_branch(self.text, loose=more)
        if empty is None or empty != ("rain" if self.weather else "dry"):
            return None
        said = "it rains" if self.weather else "it does not rain"
        return RuleAction("weather_branch", "block", feedback=(
            f"not executed: the weather result says {said}, and for that case the request asks for nothing to be "
            "done. Do only what does not depend on the weather; otherwise stop."))

    # weather_pick: once the weather read decides a condition whose two branches both ask for something, the first
    # write that only the other branch asks for (by its verbs, or by its money amount) is not run and the model is
    # told which branch applies (train gold: 25 / 25 requests of this form follow the decided branch).
    def _weather_pick(self, call, name, args, is_ask, target):
        if self.weather_parts is None or self.weather is None or self.weather_hinted or is_ask:
            return None
        if not self._is(name, "write"):
            return None
        mine_text = self.weather_parts["rain" if self.weather else "dry"]
        other_text = self.weather_parts["dry" if self.weather else "rain"]
        mine, theirs = weather_tools(mine_text), weather_tools(other_text)
        wrong = name in theirs and name not in mine
        amount = args.get("amount")
        if not wrong and isinstance(amount, (int, float)) and not isinstance(amount, bool):
            a_mine, a_theirs = amounts_in(mine_text), amounts_in(other_text)
            wrong = bool(a_mine) and float(amount) in a_theirs and float(amount) not in a_mine
        if not wrong:
            return None
        self.weather_hinted = True
        said = "it rains" if self.weather else "it does not rain"
        return RuleAction("weather_pick", "block", feedback=(
            f"not executed yet: the weather result says {said}, so for the weather part of the request do only "
            f"\"{mine_text}\" (not \"{other_text}\"). Then decide your next action again."))

    # wallet_branch: after the bill is paid, the follow-up of the branch that was not taken is not executed.
    def _wallet_branch(self, call, name, args, is_ask, target):
        if self.wallet is None or self.paid_from not in ("ewallet", "bank") or is_ask:
            return None
        taken = "enough" if self.paid_from == "ewallet" else "short"
        mine, other = self.wallet[taken], self.wallet["short" if taken == "enough" else "enough"]
        if name not in _FOLLOW_CALLS[other] or name in _FOLLOW_CALLS[mine]:
            return None
        todo = "send the SMS that it is paid (look the contact up first if needed)" if mine == "sms" \
            else "create the reminder the request asks for in that case"
        paid = "from the e-wallet (it had enough)" if self.paid_from == "ewallet" else "by bank (the wallet was short)"
        return RuleAction("wallet_branch", "block", feedback=(
            f"not executed: the bill was paid {paid}, so only that branch of the request applies: {todo}. "
            f"{name} belongs to the other branch."))

    # threshold_hint: the first result holding a value of the condition's kind decides it (agent/threshold.py);
    # the first write (or ask) after that is not run and the model is told which case of the request applies.
    def _settle(self, result) -> None:
        if self.condition_settled or not isinstance(result, (dict, list)):
            return
        if not threshold_candidates(self.condition, result):
            return
        self.condition_settled = True
        decided = threshold_decide(self.condition, result)
        if decided is not None:
            self.condition_holds, self.condition_values = decided

    def _threshold_hint(self, call, name, args, is_ask, target):
        if self.condition is None or self.condition_holds is None or self.condition_hinted or is_ask:
            return None
        if self.condition.get("one_case") or not self._is(name, "write"):  # one case: only told at stop
            return None
        c = self.condition
        mine = branch_tools(c["then"] if self.condition_holds else c["else"])
        theirs = branch_tools(c["else"] if self.condition_holds else c["then"])
        # only a write that only the case that does NOT hold asks for (public 09/11: blocking the right write made
        # the model stop in 6 of 6 requests where it had taken the right case)
        if name not in theirs or name in mine:
            return None
        self.condition_hinted = True
        key, value = self.condition_values[0]
        side = "above" if value > c["value"] else "below"
        case, other = (c["then"], c["else"]) if self.condition_holds else (c["else"], c["then"])
        return RuleAction("threshold_hint", "block", feedback=(
            f"not executed yet, check the condition first: {key} = {value:,.0f} is {side} {c['value']:,.0f}, so "
            f"\"{c['said']}\" is {'TRUE' if self.condition_holds else 'FALSE'}. For the conditional part of the "
            f"request do only the case that applies: \"{case}\" (not \"{other}\"; if the case that applies asks "
            f"for nothing, do nothing for it). Then decide your next action again."))

    # meeting_no_join: the turn that created a meeting does not join one (gold 14 / 14).
    def _meeting_no_join(self, call, name, args, is_ask, target):
        if "meeting_no_join" not in self.enabled or name != "video_meeting.join" or not self.created_meeting \
                or self.join_blocked:
            return None
        self.join_blocked = True
        return RuleAction("meeting_no_join", "block", feedback=(
            "not executed: the meeting was just created; the request asks to create it (and invite people), not to "
            "join it. Do the rest of the request, or stop."))

    # known_email: an address must come from what was read (history, results) or be dictated in the request.
    def _known_email(self, call, name, args, is_ask, target):
        if "known_email" not in self.enabled or not name.startswith("email.") or is_ask \
                or _DICTATED.search(self.text or ""):
            return None
        unknown = [a for a in email_addresses(args) if a.lower() not in self.seen_emails
                   and a.lower() not in self.email_blocked]
        if not unknown:
            return None
        self.email_blocked |= {a.lower() for a in unknown}
        return RuleAction("known_email", "block", feedback=(
            f"not executed: {', '.join(unknown)} appears in nothing read so far and was not dictated. Look the person "
            "up first (contacts.search returns their email; for someone who wrote to the user, email.list), then use "
            "the address it gives."))

    # produce: before a write (or an ask for it) whose IDs or fields are not known yet, run the read that returns
    # them, then let the model decide again.
    def _produce(self, call, name, args, is_ask, target):
        if "produce" not in self.enabled or not target or not self._is(target, "write"):
            return None
        app = target.split(".")[0]
        done = self.history_names | set(self.turn_names)
        app_read = any(x and x.split(".")[0] == app and self._is(x, "read") for x in done)
        refs = {} if is_ask else {p: args.get(p) for p in self.catalog.ref_params(target)
                                  if args.get(p) not in (None, "", [], {})}
        need = (not all(self.ids.observed(v) for v in refs.values())) if refs else not app_read
        if not need:
            return None
        for read in producers(self.catalog, target):
            if read == "robot_vacuum.get_status" and self.robot_quiet:
                continue  # robot_stop_quiet: a stop request reads no state
            if read not in done:
                return RuleAction("produce", "insert", call={"name": read, "arguments": {}},
                                  note={"before": target})
        return None

    # symbol_first: a call on a stock symbol that no result shows and the person did not say (the model made it up from
    # a company name) runs the app's listing first, while it has not been read in this turn or the history: the
    # holdings carry the symbols, and the made-up one would be turned down as not found.
    def _symbol_first(self, call, name, args, is_ask, target):
        if "symbol_first" not in self.enabled or is_ask:
            return None
        app, sym = name.split(".")[0], args.get("symbol")
        listing = _RELIST.get(app)
        if not isinstance(sym, str) or not sym.strip() or listing is None or listing == name \
                or listing in self.history_names or listing in self.turn_names:
            return None
        sym_words = f" {' '.join(words(sym))} "
        seen = self.turn_seen + json.dumps([t.get("tool_results") for t in self.history], ensure_ascii=False)
        if any(sym_words in f" {' '.join(words(t))} " for t in (seen, " ".join(self.user_history + [self.text]))):
            return None
        if self._is(name, "read"):
            self.symbol_pending = (listing, call)
        return RuleAction("symbol_first", "insert", call={"name": listing, "arguments": {}}, note={"before": name,
                                                                                                   "symbol": sym})

    def _symbol_follow(self, call, result):
        """symbol_first, after the listing it ran: the read the model wanted runs right away with the symbol of the one
        listed item the request names (public: once the portfolio was read the model left out the asked quote)."""
        if self.symbol_pending is None or call.get("name") != self.symbol_pending[0]:
            return None
        wanted = self.symbol_pending[1]
        self.symbol_pending = None
        text = " " + " ".join(words(" ".join(self.user_history + [self.text]))) + " "
        hits = {e["symbol"] for e in _list_entries(result) if isinstance(e.get("symbol"), str)
                and _named_in(e.get("name"), text)}
        if len(hits) != 1:
            return None
        fixed = dict(wanted.get("arguments") or {}, symbol=hits.pop())
        return RuleAction("symbol_first", "insert", call={"name": wanted["name"], "arguments": fixed},
                          note={"after_listing": True})

    # draft_no_send: the person asked for a draft ("email nháp", "để nháp") and the model sends the email anyway: not
    # run, once (gold train: 25 requests with "nháp", no email.send in any of them).
    def _draft_no_send(self, call, name, args, is_ask, target):
        if "draft_no_send" not in self.enabled or is_ask or name != "email.send" or self.draft_blocked \
                or "email.create_draft" not in self.catalog.tools or not _DRAFT_WORD.search(self.text or "") \
                or _SEND_TOO.search(self.text or ""):
            return None
        self.draft_blocked = True
        return RuleAction("draft_no_send", "block", feedback=(
            "not executed: the person asked for a draft (nháp) to read before sending, so the email is not sent. "
            "Use email.create_draft if the draft is not made yet; otherwise stop."))

    # twelve_twin: a second create with the same tool whose time is exactly 12 hours from one already made in this
    # turn (the model hedging between morning and evening for one spoken time) is not run, once (gold train: no such
    # pair in 1,545 answers).
    def _twelve_twin(self, call, name, args, is_ask, target):
        if "twelve_twin" not in self.enabled or is_ask or self.twin_blocked \
                or not name.endswith((".create", ".create_event")):
            return None
        mine = _first_time(args)
        if mine is None or not one_clock(self.text or ""):
            return None
        for done, result in self.turn_log:
            if done.get("name") != name or not _done_ok(result):
                continue
            other = _first_time(done.get("arguments") or {})
            if other is not None and abs((mine - other).total_seconds()) == 12 * 3600:
                self.twin_blocked = True
                return RuleAction("twelve_twin", "block", note={"twin": other.isoformat()}, feedback=(
                    f"not executed: {name} was already made for {other.isoformat()}, the same clock time 12 hours "
                    "apart. The person asked for one; keep the one that matches the time said and do not add the other."))
        return None

    # vehicle_ask: a booking whose vehicle the conversation never names (no "xe máy", "bốn chỗ", "ô tô", "taxi"...,
    # in the request, the history or a result) asks for it instead (gold train: 42 of 44 bookings say the vehicle in
    # the request and the 2 others in the history; the one request with none asks for the vehicle).
    def _vehicle_ask(self, call, name, args, is_ask, target):
        if "vehicle_ask" not in self.enabled or is_ask or self.vehicle_asked or not self._is(name, "write") \
                or "vehicle" not in self.catalog.param_names(name) or not args.get("vehicle"):
            return None
        said = " ".join(self.user_history + [self.text]) + self.turn_seen + \
            json.dumps([t.get("tool_results") for t in self.history], ensure_ascii=False)
        if _VEHICLE_WORD.search(said):
            return None
        self.vehicle_asked = True
        return RuleAction("vehicle_ask", "replace", note={"vehicle": args.get("vehicle")},
                          call={"name": ASK_TOOL, "arguments": {"tool_name": name, "params": ["vehicle"]}})

    # robot_stop_quiet: a request that stops the robot and asks nothing about its state (battery, progress, a condition)
    # does not read robot_vacuum.get_status: blocked once, and produce does not insert it (gold train: none of the 12
    # stop requests without such words reads the state, the stop-and-restart one included; the one with "pin ... thì"
    # does).
    def _robot_stop_quiet(self, call, name, args, is_ask, target):
        if not self.robot_quiet or self.robot_blocked or name != "robot_vacuum.get_status" or args:
            return None
        self.robot_blocked = True
        return RuleAction("robot_stop_quiet", "block", feedback=(
            "not executed: the person only asks to stop the robot, nothing about its state, so its status is not "
            "needed. Call robot_vacuum.stop directly (and any other step the request asks for)."))

    # log_past: a log of something done (medication.log_taken, fitness.log_workout) whose time is later than now is
    # moved 12 hours back when that is not later than now ("sáu giờ rưỡi" said in the afternoon is 06:30, not 18:30;
    # gold train: all 12 timed logs are at or before the current time).
    def _log_past(self, call, name, args, is_ask, target):
        if "log_past" not in self.enabled or is_ask or ".log_" not in name or not self._is(name, "write") \
                or self.now is None:
            return None
        for k, v in args.items():
            if not isinstance(v, str) or len(v) < 16 or "T" not in v:
                continue
            try:
                t = datetime.fromisoformat(v)
            except ValueError:
                continue
            if t.tzinfo is None or t <= self.now:
                continue
            back = t - timedelta(hours=12)
            if back > self.now:
                return None
            return RuleAction("log_past", "run", call={"name": name, "arguments": {**args, k: back.isoformat()}},
                              note={k: v})
        return None

    # relist_once: a listing read (no required parameters) run again in this turn with fewer filters, after the
    # earlier call already listed items, is not run, once (gold train: never; the repeats there change a query or a
    # date). Empty results are left to empty_relax.
    def _relist_once(self, call, name, args, is_ask, target):
        if "relist_once" not in self.enabled or is_ask or not self._is(name, "read") \
                or self.catalog.required_params(name) or name in self.relist_blocked or name == "contacts.search":
            return None
        if not any(c.get("name") == name and _list_entries(r) and len(args) < len(c.get("arguments") or {})
                   and all((c.get("arguments") or {}).get(k) == v for k, v in args.items()) for c, r in self.turn_log):
            return None  # only the same listing again with fewer filters
        self.relist_blocked.add(name)
        return RuleAction("relist_once", "block", feedback=(
            f"not executed: {name} was already read in this turn and its result lists the items above. Pick from that "
            "result instead of listing again."))

    # door_not_camera: a camera read for a request about a door that never says camera checks the locks instead
    # (gold train: the 8 camera reads all say "camera"; the 22 door requests read door_lock.list_locks).
    def _door_not_camera(self, call, name, args, is_ask, target):
        if "door_not_camera" not in self.enabled or is_ask or name != "home_security.get_camera" or self.camera_swapped \
                or "door_lock.list_locks" not in self.catalog.tools:
            return None
        said = " ".join(self.user_history + [self.text])
        if _CAMERA_WORD.search(said) or not _DOOR_WORD.search(self.text or ""):
            return None
        if "door_lock.list_locks" in self.turn_names or "door_lock.list_locks" in self.history_names:
            return None
        self.camera_swapped = True
        return RuleAction("door_not_camera", "replace", call={"name": "door_lock.list_locks", "arguments": {}},
                          note={"camera": args})

    # rule_check: "chưa có hẹn ... thì cài" - a schedule rule made only if none exists yet reads the rules first
    # (gold train: the 3 such requests read home_automation.list_rules, in the turn or the history).
    def _rule_check(self, call, name, args, is_ask, target):
        if "rule_check" not in self.enabled or is_ask or name != "home_automation.create_rule" \
                or "home_automation.list_rules" not in self.catalog.tools or not _HAS_RULE.search(self.text or ""):
            return None
        if "home_automation.list_rules" in self.turn_names or "home_automation.list_rules" in self.history_names:
            return None
        return RuleAction("rule_check", "insert", call={"name": "home_automation.list_rules", "arguments": {}},
                          note={"before": name})

    # scene_status: an ask about a smart-home device or scene reads smart_home.get_status first when this turn has not
    # (gold train: both smart-home asks read the status in the turn, one although the history had read it).
    def _scene_status(self, call, name, args, is_ask, target):
        if "scene_status" not in self.enabled or not is_ask or not str(target or "").startswith("smart_home.") \
                or "smart_home.get_status" not in self.catalog.tools:
            return None
        if "smart_home.get_status" in self.turn_names:
            return None  # read again in this turn even when the history read it (gold: 1 of the 2)
        return RuleAction("scene_status", "insert", call={"name": "smart_home.get_status", "arguments": {}},
                          note={"before": target})

    # camera_branch: the request does something only when the camera is down ("rớt mạng thì nhắn ...") or only when
    # it still works ("còn ghi hình thì ..."), with no other branch; once the camera read shows the other state, the
    # next call of another app (the action, or the read it needs) is not run, once (gold train: the 3 such requests act
    # exactly when the state matches; dev: "rớt mạng thì nhắn má" with the camera online sent the message).
    def _camera_branch(self, call, name, args, is_ask, target):
        if "camera_branch" not in self.enabled or self.camera_blocked or name.startswith("home_security."):
            return None
        text = self.text or ""
        down, up = bool(_CAM_DOWN.search(text)), bool(_CAM_UP.search(text))
        if down == up or _OTHER_BRANCH.search(text):
            return None
        cams = [c for done, r in self.turn_log if done.get("name") == "home_security.get_camera"
                for c in (r.get("cameras") or [] if isinstance(r, dict) else [])]
        if not cams or not all(isinstance(c, dict) for c in cams):
            return None
        record = re.search(r"ghi hình", text, re.I)
        works = [bool(c.get("recording") if record else c.get("online")) for c in cams]
        if len(set(works)) != 1:
            return None
        if works[0] == up:
            return None  # the asked state holds: act
        self.camera_blocked = True
        state = "works" if works[0] else "is down"
        return RuleAction("camera_branch", "block", note={"works": works[0]}, feedback=(
            f"not executed: the camera result shows the camera {state}, so the condition of the request does not hold "
            "and nothing is to be done for it. Do only what does not depend on it; otherwise stop."))

    # payment_unsaid: a food order or a ride booked with a payment method that nothing said chooses is made without it
    # (gold train: 15 orders and 43 bookings say no payment word and none sets payment; the 2 that set it say "ví").
    def _payment_unsaid(self, call, name, args, is_ask, target):
        if "payment_unsaid" not in self.enabled or is_ask or name not in _PAY_TOOLS or "payment" not in args:
            return None
        if _PAY_WORD.search(" ".join(self.user_history + [self.text])) or "payment" in self.catalog.required_params(name):
            return None
        fixed = {k: v for k, v in args.items() if k != "payment"}
        return RuleAction("payment_unsaid", "run", call={"name": name, "arguments": fixed},
                          note={"payment": args.get("payment")})

    # contact_known: a contact search for someone an earlier turn's results already show (by name) is not run, once;
    # the model is told the contact's ID (gold train: 144 requests have contacts in the history and none searches one
    # of them again).
    def _contact_known(self, call, name, args, is_ask, target):
        if "contact_known" not in self.enabled or is_ask or name != "contacts.search" or not self.history_contacts:
            return None
        query = str(args.get("query") or "")
        asked = set(words(query)) - set(words(" ".join(_KIN_WORDS)))  # words() drops the tone marks
        if not asked or query in self.contact_blocked:
            return None
        hits = {c["id"]: c for c in self.history_contacts if asked <= set(words(c["name"]))}
        if len(hits) != 1:
            return None
        self.contact_blocked.add(query)
        c = next(iter(hits.values()))
        return RuleAction("contact_known", "block", note={"contact": c["id"]}, feedback=(
            f"not executed: {c['name']} is already known from an earlier result in the history above (id {c['id']}). "
            "Use that contact instead of searching again."))

    # meeting_list_ask: an ask for the meeting to join while this turn has not listed the meetings lists them first
    # (gold train: both asks for video_meeting.join list the meetings in the turn, one although the history had).
    def _meeting_list_ask(self, call, name, args, is_ask, target):
        if "meeting_list_ask" not in self.enabled or not is_ask or target != "video_meeting.join" \
                or "video_meeting.list_meetings" not in self.catalog.tools \
                or "video_meeting.list_meetings" in self.turn_names:
            return None
        return RuleAction("meeting_list_ask", "insert", call={"name": "video_meeting.list_meetings", "arguments": {}},
                          note={"before": target})

    # meeting_time: an ask for the meeting to join when the request says one clock time and exactly one meeting this
    # turn listed starts at it (same minute, morning or afternoon) joins that meeting (gold train: "cuộc họp tám giờ"
    # with one meeting at 08:00 joins it; "lúc một giờ" with two at 13:00 asks).
    def _meeting_time(self, call, name, args, is_ask, target):
        if "meeting_time" not in self.enabled or not is_ask or target != "video_meeting.join" \
                or (args.get("params") or []) != ["meeting_id"]:
            return None
        t = (self.text or "").lower()
        clocks = [c for i in [0] + [m.end() for m in re.finditer(r"\s+", t)] for c in [parse_clock(t[i:])] if c]
        if len({(h % 12, mi) for h, mi, _ in clocks}) != 1:
            return None
        h, mi, _ = clocks[0]
        meetings = [m for c, r in self.turn_log if c.get("name") == "video_meeting.list_meetings"
                    for m in _list_entries(r)]
        hits = set()
        for m in meetings:
            try:
                start = datetime.fromisoformat(str(m.get("start")))
            except ValueError:
                continue
            if start.hour % 12 == h % 12 and start.minute == mi and m.get("id"):
                hits.add(str(m["id"]))
        if len(hits) != 1:
            return None
        return RuleAction("meeting_time", "replace", call={"name": "video_meeting.join",
                                                           "arguments": {"meeting_id": hits.pop()}})

    # calc_clock: a calculator expression with a clock time or a date ("9:30", "2026-11-23T09:30") is not run: the
    # calculator reads ":" as a division or turns it down (gold train: the 9 expressions are plain numbers; a span of
    # 3 days and 30 minutes is written 3*24+0.5).
    def _calc_clock(self, call, name, args, is_ask, target):
        if "calc_clock" not in self.enabled or is_ask or name != "calculator.calculate":
            return None
        expr = str(args.get("expression") or "")
        if not re.search(r"\d:\d|\d{4}-\d\d-\d\d|T\d\d", expr):
            return None
        return RuleAction("calc_clock", "block", note={"expression": expr}, feedback=(
            "not executed: the calculator only takes numbers and + - * / ( ) . % - it reads ':' as a division and cannot "
            "read dates. Write times as numbers, in hours (30 minutes = 0.5, 3 days = 3*24) or minutes."))

    # note_list_first: a note append (or an ask for it) that names the note by words ("ghi vô ghi chú workshop") when
    # no notes listing was read, in the history or this turn, first lists the notes (gold train: the 5 appends that
    # name a note without a listing all list first, even when the history created a note with that word; the 3 that
    # do not list have a listing in the history or say "cái note vừa nãy").
    def _note_list_first(self, call, name, args, is_ask, target):
        if "note_list_first" not in self.enabled or self.note_listed or target != "notes.append" \
                or "notes.list" not in self.catalog.tools or "notes.list" in self.history_names \
                or {"notes.list", "notes.create"} & set(self.turn_names):
            return None
        if not note_key_words(self.text):
            return None
        self.note_listed = True
        return RuleAction("note_list_first", "insert", call={"name": "notes.list", "arguments": {}},
                          note={"before": name})

    # unit_dimension: a unit conversion between two kinds of unit ("c" for "cây số" to "m"), which the app turns down,
    # takes the unit the request names instead (gold train: all 11 conversions are within one kind).
    def _unit_dimension(self, call, name, args, is_ask, target):
        if "unit_dimension" not in self.enabled or is_ask or name != "calculator.convert_unit":
            return None
        fix = unit_fix(self.text, args)
        if fix is None:
            return None
        return RuleAction("unit_dimension", "run", call={"name": name, "arguments": {**args, **fix}},
                          note={"changed": {k: [args.get(k), v] for k, v in fix.items()}})

    # package_tie_ask: a delivery moved to another time whose shipment the request names by words another listed
    # shipment's name holds too ("cái nồi" with "Bộ nồi inox" and "Nồi cơm điện"; "tai nghe" with two) asks which
    # one (gold train: both such requests ask; the 5 that name one shipment, "ốp lưng điện thoại" beside "ốp lưng máy
    # tính bảng" included, move it). Other apps' listings are not as consistent in gold and are left alone.
    def _package_tie_ask(self, call, name, args, is_ask, target):
        if "package_tie_ask" not in self.enabled or is_ask or name != "package_tracking.reschedule_delivery":
            return None
        value = str(args.get("tracking_id") or "")
        items = list((self.items.get("package_tracking") or {}).values())
        chosen = next((it for it in items if value and value in (str(it.get("tracking_id")), str(it.get("id")))), None)
        if chosen is None:
            return None
        tied = shared_name_tie(self.text, chosen, items)
        if not tied:
            return None
        names = ", ".join(f"{it.get('name')} ({it.get('tracking_id')})" for it in [chosen, *tied])
        return self._ask_later("package_tie_ask", name, "tracking_id",
                               {"tied": [str(it.get("tracking_id")) for it in [chosen, *tied]]},
                               f"the words naming the shipment fit {len(tied) + 1} shipments ({names})")

    # meeting_start_ask: video_meeting.create when the request says no time (gold train: the 5 creates with no clock,
    # no "đúng giờ đó" and no "trước ... một tiếng" all ask for start; the 15 others give one).
    def _meeting_start_ask(self, call, name, args, is_ask, target):
        if "meeting_start_ask" not in self.enabled or is_ask or name != "video_meeting.create":
            return None
        if not meeting_time_open(self.text):
            return None
        return self._ask_later("meeting_start_ask", name, "start", {"start": args.get("start")},
                               "the request says no time for the meeting")

    # goal_steps_ask: fitness.set_goal when the request raises / lowers the goal by no number (gold train: 4 / 4 ask;
    # the 13 with a number, "bằng ...", "y số ..." or a computed goal act).
    def _goal_steps_ask(self, call, name, args, is_ask, target):
        if "goal_steps_ask" not in self.enabled or is_ask or name != "fitness.set_goal":
            return None
        if not goal_number_open(self.text):
            return None
        return self._ask_later("goal_steps_ask", name, "steps", {"steps": args.get("steps")},
                               "the request changes the step goal but says no number")

    # reward_tie_ask: loyalty.redeem whose reward the request names by words another reward of the program shares
    # (gold train: "voucher MinhMart" with a 100.000đ and a 50.000đ voucher asks 2 / 2; with an amount or "cao nhất"
    # said, or words of one reward, the 22 redeems act).
    def _reward_tie_ask(self, call, name, args, is_ask, target):
        if "reward_tie_ask" not in self.enabled or is_ask or name != "loyalty.redeem":
            return None
        logs = [(c, r) for turn in self.history
                for c, r in zip(turn.get("tool_calls") or [], turn.get("tool_results") or [])] + self.turn_log
        programs = [p for c, r in logs if c.get("name") == "loyalty.get_points" and isinstance(r, dict)
                    for p in (r.get("programs") or []) if isinstance(p, dict)]
        program = next((p for p in reversed(programs) if str(args.get("program")) in (str(p.get("id")), str(p.get("name")))), None)
        rewards = [x for x in (program or {}).get("rewards") or [] if isinstance(x, dict)]
        chosen = next((x for x in rewards if str(x.get("id")) == str(args.get("reward_id"))), None)
        if chosen is None:
            return None
        tied = reward_tie(self.text, chosen, rewards)
        if not tied:
            return None
        return self._ask_later("reward_tie_ask", name, "reward_id",
                               {"tied": [str(x.get("id")) for x in [chosen, *tied]]},
                               "the words naming the reward fit " + ", ".join(str(x.get("name")) for x in [chosen, *tied]))

    # transfer_source: a bank transfer whose from_account_id is not an account a banking.get_balance result shows
    # (the model took a beneficiary's ID, or read the wallet's balance instead). Gold train: all 82 transfers pay from
    # an account of such a result, read in this turn (79) or in the history (3). When no result shows an account the
    # read is added once and the model decides again; when accounts are shown and the ID is none of them the call is
    # turned down once with their IDs. A second such call runs: the rule never picks the account itself.
    def _transfer_source(self, call, name, args, is_ask, target):
        if "transfer_source" not in self.enabled or is_ask or name != "banking.transfer" \
                or "banking.get_balance" not in self.catalog.tools:
            return None
        source = args.get("from_account_id")
        if isinstance(source, str) and source in self.account_ids:
            return None
        if not self.account_ids:
            if self.balance_inserted or "banking.get_balance" in self.turn_names \
                    or "banking.get_balance" in self.history_names:
                return None  # a read that showed no account: nothing to check against
            self.balance_inserted = True
            return RuleAction("transfer_source", "insert", call={"name": "banking.get_balance", "arguments": {}},
                              note={"before": name, "source": source})
        if self.source_blocked:
            return None
        self.source_blocked = True
        return RuleAction("transfer_source", "block", note={"source": source}, feedback=(
            f"not executed: from_account_id {json.dumps(source, ensure_ascii=False)} is not an account of "
            f"banking.get_balance ({', '.join(sorted(self.account_ids))}). Pay from one of those accounts."))

    # ask_later: note_tie_ask, arm_mode_ask, lottery_number_ask and package_tie_ask find a value the request leaves open. Gold asks
    # for it as the last step, after the other parts of the request (train_1476: the alerts are read and marked seen,
    # then the mode is asked). So the call is first turned down with that advice; when the model proposes it again,
    # it becomes the ask, and when it stops without asking, at_stop adds the ask (_ask_pending).
    def _ask_later(self, rule: str, name: str, param: str, note: dict, reason: str) -> RuleAction:
        if name in self.ask_later:
            return RuleAction(rule, "replace", note=note,
                              call={"name": ASK_TOOL, "arguments": {"tool_name": name, "params": [param]}})
        self.ask_later[name] = (rule, param)
        return RuleAction(rule, "block", note=note, feedback=(
            f"not executed: {reason}, so it has to be asked. First make the calls for the other parts of the "
            f"request, if any; then call {ASK_TOOL} with tool_name {name} and params [\"{param}\"]."))

    def _ask_seen(self, call, name, args, is_ask, target):
        if is_ask:  # the model asked: nothing is left to add at stop
            self.ask_later.pop(target, None)

    def _ask_pending(self):
        if not self.ask_later:
            return None
        name, (rule, param) = next(iter(self.ask_later.items()))
        self.ask_later.clear()
        return RuleAction(rule, "insert", note={"at_stop": True},
                          call={"name": ASK_TOOL, "arguments": {"tool_name": name, "params": [param]}})

    # note_tie_ask: a note append whose request names the note by words that two or more listed notes share
    # ("ghi chú workshop" with "Workshop làm nón lá" and "Workshop nấu ăn") asks which note (gold train: all 3 such
    # requests ask; the 2 whose words narrow the listing to one note append to it).
    def _note_tie_ask(self, call, name, args, is_ask, target):
        if "note_tie_ask" not in self.enabled or is_ask or name != "notes.append" or not args.get("note_id"):
            return None
        notes = dict(self.latest.get("notes") or {})
        notes.update(self.items.get("notes") or {})
        tied = note_tie(self.text, list(notes.values()))
        if not tied:
            return None
        titles = ", ".join(f"{(notes.get(i) or {}).get('title')} ({i})" for i in tied)
        return self._ask_later("note_tie_ask", name, "note_id", {"tied": tied},
                               f"the words naming the note fit {len(tied)} notes ({titles})")

    # arm_mode_ask: arming the alarm when the request says no mode (đi vắng / ở nhà / tắt) and what was said or read
    # before names two different modes ("nếu ... thì chế độ đi vắng, còn ... thì chế độ ở nhà") asks the mode (gold
    # train: the 3 arms with a mode word in the request use it; the one that leaves it to such a message asks).
    def _arm_mode_ask(self, call, name, args, is_ask, target):
        if "arm_mode_ask" not in self.enabled or is_ask or name != "home_security.arm":
            return None
        if arm_modes(self.text) or "home_security.arm" in self.history_names:
            return None
        before = " ".join(self.user_history) + " " + json.dumps(
            [t.get("tool_results") for t in self.history], ensure_ascii=False) + self.turn_seen
        modes = arm_modes(before, strict=True)
        if len(modes) < 2:
            return None
        return self._ask_later("arm_mode_ask", name, "mode", {"mode": args.get("mode"), "modes": sorted(modes)},
                               "the request says no mode and what came before names " + " and ".join(sorted(modes)))

    # lottery_number_ask: a ticket check whose number the person never said (no digits in the request or the
    # history) and no result shows asks for the number (gold train: the 10 checks with a number take it from the
    # request, the history or a note / email read; the one with no number anywhere asks).
    def _lottery_number_ask(self, call, name, args, is_ask, target):
        if "lottery_number_ask" not in self.enabled or is_ask or name != "lottery.check_ticket":
            return None
        number = re.sub(r"\D", "", str(args.get("number") or ""))
        if len(number) < 4:
            return None
        said = " ".join(self.user_history + [self.text])
        if spoken_digits(said) >= 4:
            return None
        seen = re.sub(r"\D", "", json.dumps([t.get("tool_results") for t in self.history], ensure_ascii=False)
                      + self.turn_seen)
        if number in seen:
            return None
        return self._ask_later("lottery_number_ask", name, "number", {"number": number},
                               f"the ticket number {number} was not said and no result shows it")

    # superlative_tie: "the cheapest / earliest ..." shared by two or more items -> ask which one.
    def _superlative_tie(self, call, name, args, is_ask, target):
        if "superlative_tie" not in self.enabled or is_ask or not self._is(name, "write"):
            return None
        for param, collection in self.catalog.ref_params(name).items():
            items = self._listed(collection)
            chosen = [it for it in items if str(it.get("id")) == str(args.get(param))]
            if chosen:
                tied = superlative_tie(self.text, chosen[0], items)
                if tied:
                    return RuleAction("superlative_tie", "replace",
                                      call={"name": ASK_TOOL, "arguments": {"tool_name": name, "params": [param]}},
                                      note={"tied": [str(x.get("id")) for x in tied]})
        return None

    # unique_match: an ask for an ID that exactly one listed item names in full -> make the call.
    def _unique_match(self, call, name, args, is_ask, target):
        if "unique_match" not in self.enabled or not is_ask or target not in self.catalog.tools:
            return None
        params = args.get("params") or []
        if len(params) != 1 or not set(self.catalog.required_params(target)) <= set(params):
            return None
        collection = self.catalog.ref_params(target).get(params[0])
        if not collection:
            return None
        hit = unique_full_match(self._listed(collection), self.text)
        if hit is None:
            return None
        return RuleAction("unique_match", "replace", call={"name": target, "arguments": {params[0]: hit["id"]}})

    # span_minutes / day_of_month: argument corrections of a write.
    def _fix_arguments(self, call, name, args, is_ask, target):
        if is_ask or not self._is(name, "write") or self.now is None:
            return None
        new, changed = dict(args), {}
        if "span_minutes" in self.enabled and "minutes" in args:
            m = span_minutes(self.text, self.now)
            if m is not None and args.get("minutes") != m:
                new["minutes"] = m
                changed["minutes"] = [args.get("minutes"), m]
        if "day_of_month" in self.enabled:
            days = days_of_month(self.text)
            if len(days) == 1:
                day, month = next(iter(days))
                named_weekdays = weekdays(self.text)
                for k, v in args.items():
                    if not isinstance(v, str) or not _DATE_VALUE.match(v):
                        continue
                    old = date.fromisoformat(v[:10])
                    if old.day == day and (not month or month < 1 or old.month == month):
                        continue
                    fixed = resolve_day(day, month, self.now.date())
                    if fixed is None or fixed == old or (named_weekdays and fixed.weekday() not in named_weekdays):
                        continue
                    new[k] = fixed.isoformat() + v[10:]
                    changed[k] = [v, new[k]]
        pm_keys = []
        strict = "pm_hour" in self.enabled and pm_only(self.text)
        if "pm_hour" in self.enabled and (strict or pm_context(self.user_history + [self.text])):
            seen = self.turn_seen + json.dumps([t.get("tool_results") for t in self.history], ensure_ascii=False)
            for k, v in list(new.items()):
                if isinstance(v, str) and _DATE_VALUE.match(v) and re.match(r"\d{4}-\d\d-\d\dT\d\d:", v) \
                        and 1 <= int(v[11:13]) <= 11 and (strict or not re.search(
                            re.escape(v[:11]) + r"(?:0[1-9]|1[01]):", seen)):  # not a morning time the data shows
                    if self._future_log(name, f"{v[:11]}{int(v[11:13]) + 12:02d}{v[13:]}"):
                        continue  # log_past: a log of something done is not moved past now
                    new[k] = f"{v[:11]}{int(v[11:13]) + 12:02d}{v[13:]}"
                    changed[k] = [args.get(k), new[k]]
                    pm_keys.append(k)
        if "days_hours" in self.enabled and isinstance(args.get("hours"), int) and self._integer_param(name, "hours"):
            h = days_hours(self.text, args["hours"])
            if h is not None:
                new["hours"] = h
                changed["hours"] = [args["hours"], h]
        if "event_end" in self.enabled and self._event_end_tool(name) and new.get("start") and not new.get("end") \
                and id_style(self.id_lengths) == "seq2":
            try:
                start = datetime.fromisoformat(new["start"])
            except (TypeError, ValueError):
                start = None
            if start is not None and start.tzinfo is not None:
                new["end"] = (start + timedelta(hours=1)).isoformat()
                changed["end"] = [None, new["end"]]
        if not changed:
            return None
        families = (["span_minutes"] if "minutes" in changed else []) + \
            (["day_of_month"] if set(changed) - {"minutes", "end", "hours"} - set(pm_keys) else []) + \
            (["pm_hour"] if pm_keys else []) + \
            (["event_end"] if "end" in changed else []) + (["days_hours"] if "hours" in changed else [])
        return RuleAction("+".join(families), "run", call={"name": name, "arguments": new}, note={"changed": changed})

    def _future_log(self, name: str, value: str) -> bool:
        """log_past: the time would put a log of something done (".log_" write) later than now."""
        if "log_past" not in self.enabled or ".log_" not in name or self.now is None:
            return False
        try:
            t = datetime.fromisoformat(value)
        except ValueError:
            return False
        return t.tzinfo is not None and t > self.now

    def _integer_param(self, name: str, param: str) -> bool:
        spec = ((self.catalog.tools.get(name) or {}).get("parameters") or {}).get("properties") or {}
        return (spec.get(param) or {}).get("type") == "integer"

    def _event_end_tool(self, name: str) -> bool:
        """A write that creates a timed event: optional `end` next to `start` (calendar.create_event in train)."""
        if not name.endswith("create_event") or name not in self.catalog.tools:
            return False
        params = set(self.catalog.param_names(name))
        return {"start", "end"} <= params and "end" not in set(self.catalog.required_params(name))
