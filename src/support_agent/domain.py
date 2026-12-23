from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class Channel(StrEnum):
    TELEGRAM_DM = "telegram_dm"


class Direction(StrEnum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"


class CaseStatus(StrEnum):
    COLLECTING = "collecting"
    DRAFTING = "drafting"
    AWAITING_OWNER = "awaiting_owner"
    SENT = "sent"
    OWNER_REPLIED = "owner_replied"
    DISMISSED = "dismissed"
    NOT_CUSTOMER = "not_customer"
    # A follow-up the customer wrote into: their message opened a new reply case.
    SUPERSEDED = "superseded"


class CaseKind(StrEnum):
    REPLY = "reply"
    FOLLOWUP = "followup"


@dataclass(frozen=True)
class SenderIdentity:
    telegram_id: int | None
    email: str | None
    verified: bool


# A customer's image larger than this is not downloaded nor shown to the model; below the
# API's per-image limit (10 MB base64).
MAX_IMAGE_BYTES = 5 * 1024 * 1024


@dataclass(frozen=True)
class Attachment:
    media_type: str
    data: bytes


@dataclass(frozen=True)
class InboundMessage:
    channel: Channel
    thread_id: str
    external_id: str
    sender: SenderIdentity
    text: str
    attachments: tuple[Attachment, ...]
    received_at: datetime
    subscription_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class OwnerReply:
    channel: Channel
    thread_id: str
    text: str
    sent_at: datetime
    external_id: str | None = None


@dataclass(frozen=True)
class StoredMessage:
    direction: Direction
    text: str
    attachments: tuple[Attachment, ...]
    created_at: datetime
    subscription_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_input_tokens + other.cache_read_input_tokens,
            self.cache_creation_input_tokens + other.cache_creation_input_tokens,
        )
