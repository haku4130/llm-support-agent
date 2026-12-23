from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
from typing import Protocol

from support_agent.domain import Channel, InboundMessage, OwnerReply


class ChannelSink(Protocol):
    async def on_message(self, msg: InboundMessage) -> None: ...

    async def on_owner_reply(self, reply: OwnerReply) -> None: ...


@dataclass
class SendResult:
    """`sent` counts all messages delivered so far, including the `skip` ones
    from earlier attempts: a retry with skip={0, 2} that sends one more gives
    sent=3, total=3."""

    sent: int
    total: int
    error: str | None = None


# Called after each delivered part with its index and the channel's message id.
OnPart = Callable[[int, str | None], Awaitable[None]]


class ChannelAdapter(Protocol):
    channel: Channel

    async def start(self, sink: ChannelSink) -> None: ...

    async def send(
        self,
        thread_id: str,
        messages: list[str],
        skip: Collection[int] = (),
        on_part: OnPart | None = None,
    ) -> SendResult:
        """Sends the messages whose indexes are not in `skip`, in order."""
        ...
