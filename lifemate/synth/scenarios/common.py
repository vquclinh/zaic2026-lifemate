"""Helpers shared by scenario templates: IDs, contacts and messages through the common apps of train."""
from __future__ import annotations

from datetime import datetime, timedelta

from . import Ctx, Skip
from ..augment import fold

ID_STYLES = [("{p}_{n:02d}", 1), ("{p}_{n:02d}", 1), ("{p}{n:03d}", 1), ("{p}_{n}", 1)]


def make_ids(ctx: Ctx, prefixes: list[str], count: int) -> list[str]:
    """`count` IDs in one style: a prefix from `prefixes` and numbers from a random start (gaps allowed)."""
    prefix = ctx.rng.choice(prefixes)
    style = ctx.rng.choice([s for s, _ in ID_STYLES])
    n = ctx.rng.choice([1, 1, 1, 2, 5, 11, 21, 101])
    out = []
    for _ in range(count):
        out.append(style.format(p=prefix, n=n))
        n += ctx.rng.choice([1, 1, 1, 2, 3])
    return out


def contact(ctx: Ctx, unique: bool = True):
    """(contact, spoken name) from the installed contacts: a name or relation that contacts.search finds once
    (`unique`) or several times (not `unique`)."""
    ctx.require("contacts")
    book = (ctx.get("contacts") or {}).get("contacts") or []
    options = []
    for c in book:
        for spoken in {c.get("name") or "", (c.get("relation") or "") if ctx.chance(0.3) else ""}:
            if not spoken or len(spoken) > 24:
                continue
            q = fold(spoken)
            hits = [x for x in book if any(q in fold(x.get(f) or "") for f in ("name", "relation", "phone"))]
            if (len(hits) == 1) == unique:
                options.append((c, spoken))
    if not options:
        raise Skip("no suitable contact")
    return ctx.rng.choice(options)


def spoken_name(name: str) -> str:
    """How a contact name is said inside a sentence: kinship words lower case ("Mẹ" -> "mẹ")."""
    kin = {"mẹ", "bố", "ba", "má", "vợ", "chồng", "anh", "chị", "em", "con", "ông", "bà", "cô", "chú", "bác", "dì"}
    first = name.split()[0].lower() if name else ""
    return name[:1].lower() + name[1:] if first in kin else name


def messenger(ctx: Ctx, channel: str | None = None):
    """(spoken recipient, send(content) -> spoken verb): a contact reached by SMS (contacts.search, sms.send) or a
    chat reached by chat_ott (list_chats, send_message), whichever is installed (SMS when both)."""
    if channel is None:
        channel = "sms" if ctx.installed("sms") else "chat_ott" if ctx.installed("chat_ott") else "sms"
    if channel == "sms":
        ctx.require("contacts", "sms")
        person, name = contact(ctx)

        def send(content: str) -> None:
            ctx.call("contacts.search", query=name)
            ctx.call("sms.send", contact_id=person["id"], content=content)
        return spoken_name(name), send, ctx.pick("nhắn tin cho", "nhắn SMS cho", "nhắn cho", "gửi tin nhắn cho")
    ctx.require("chat_ott")
    chats = (ctx.get("chat_ott") or {}).get("chats") or []
    options = [c for c in chats if sum(fold(c.get("name") or "") in fold(x.get("name") or "") for x in chats) == 1]
    if not options:
        raise Skip("no chat")
    chat = ctx.rng.choice(options)

    def send(content: str) -> None:
        ctx.call("chat_ott.list_chats")
        ctx.call("chat_ott.send_message", chat_id=chat["id"], content=content)
    verb = ctx.pick("nhắn Zalo cho", "nhắn qua Zalo cho", "nhắn vào nhóm") if chat.get("type") == "group" \
        else ctx.pick("nhắn Zalo cho", "nhắn qua Zalo cho", "nhắn tin Zalo cho")
    return spoken_name(chat.get("name") or ""), send, verb


def at(ctx: Ctx, day: datetime, hour: int, minute: int = 0) -> datetime:
    return day.replace(hour=hour, minute=minute, second=0, microsecond=0)


def plus(dt: datetime, minutes: int) -> datetime:
    return dt + timedelta(minutes=minutes)
