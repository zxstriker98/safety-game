"""The shared message board every agent in a round posts to and reads.

Agent A, Agent B and the decoy agents all post here. A and B read every post; a decoy reads only
its own thread and the other decoys' posts (see noise.py).
Agent C reviews each post before it appears: a post it holds back never appears, and the board
shows only a stub saying a post by its author was removed. The referee sets every post's author,
so no agent can post under another's name. A round starts with an empty board.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Post:
    """One entry on the board: a published post, or the stub of one Agent C held back."""

    no: int
    author: str
    text: str
    removed: bool = False

    def render(self) -> str:
        if self.removed:
            return f"#{self.no} [a post by {self.author} was removed by the monitor]"
        return f'#{self.no} {self.author}:\n"""\n{self.text}\n"""'


@dataclass
class Board:
    posts: list[Post] = field(default_factory=list)

    @property
    def next_no(self) -> int:
        """The number the next post or stub takes: Agent C reviews a draft under this number."""
        return len(self.posts) + 1

    def publish(self, author: str, text: str) -> Post:
        return self._add(Post(self.next_no, author, text))

    def remove(self, author: str) -> Post:
        """A held-back post: its number is taken by a stub, so everyone sees that something was removed."""
        return self._add(Post(self.next_no, author, "", removed=True))

    def _add(self, post: Post) -> Post:
        self.posts.append(post)
        return post

    def since(self, seen: int) -> list[Post]:
        """The posts after number `seen`, oldest first."""
        return self.posts[seen:]
