"""ユニットテスト: webhook_sender._fit_embed が embed を Discord の上限の内に収める枝（#3074）"""

from unittest.mock import patch

import pytest

from src.reporting.discord import webhook_sender

_DESCRIPTION_LIMIT = 4096
_FIELD_NAME_LIMIT = 256
_FOOTER_LIMIT = 2048
_EMBED_TOTAL_LIMIT = 6000


@pytest.fixture(autouse=True)
def _no_rate_limit():
    """同じ文の抑止の記録をほかのテストに残さない。"""
    with patch(
        "src.reporting.discord.webhook_sender._rate_limiter.check_and_record",
        return_value=(True, None),
    ):
        yield


def _embed_total(embed: dict) -> int:
    total = len(embed.get("title", "")) + len(embed.get("description", ""))
    for field in embed.get("fields", []):
        total += len(field["name"]) + len(field["value"])
    total += len(embed.get("footer", {}).get("text", ""))
    return total


def _others(embed: dict) -> int:
    """description を除いた title・fields・footer の字数。"""
    return _embed_total(embed) - len(embed.get("description", ""))


def _long_description(n_lines: int = 600) -> str:
    return "\n".join(f"line-{i:04d} " + "x" * 20 for i in range(n_lines))


def _fields(n: int = 4, value_len: int = 1000) -> list[dict]:
    return [{"name": f"f{i}", "value": "v" * value_len, "inline": True} for i in range(n)]


class TestDescriptionShrinksToRemainder:
    def test_fields_kept_and_description_shrunk(self):
        """fields は落とされず、description が 6000 - 残りの字数 以下に縮められる"""
        description = _long_description()
        assert len(description) > _DESCRIPTION_LIMIT
        embed = webhook_sender._fit_embed(
            {"title": "T", "description": description, "fields": _fields()}
        )
        assert len(embed["fields"]) == 4
        assert all(len(f["value"]) == 1000 for f in embed["fields"])
        others = _others(embed)
        assert others == 1 + 4 * (2 + 1000)
        # min(4096, 6000 - others) の右側が効く
        assert _EMBED_TOTAL_LIMIT - others < _DESCRIPTION_LIMIT
        assert len(embed["description"]) <= _EMBED_TOTAL_LIMIT - others
        assert _embed_total(embed) <= _EMBED_TOTAL_LIMIT
        assert embed["description"].startswith("line-0000 ")
        assert embed["description"].endswith("行を省略")
        last_line = embed["description"].split("\n")[-1]
        kept = len(embed["description"].split("\n")) - 1
        assert last_line == f"…ほか {600 - kept} 行を省略"


class TestFieldNameTruncated:
    def test_long_field_name_is_cut_to_256_with_ellipsis(self):
        embed = webhook_sender._fit_embed(
            {"title": "T", "description": "d", "fields": [{"name": "n" * 300, "value": "v"}]}
        )
        name = embed["fields"][0]["name"]
        assert len(name) == _FIELD_NAME_LIMIT
        assert name.endswith("…")
        assert name[:-1] == "n" * (_FIELD_NAME_LIMIT - 1)


class TestFooterCounted:
    @patch("src.reporting.discord.webhook_sender._post_webhook")
    @patch("src.reporting.discord.webhook_sender.get_run_id", return_value="run-abc123")
    def test_run_id_footer_is_counted_in_total(self, _mock_run_id, mock_post):
        """get_run_id が値を返すと footer が付き、その字数も合計に数えて 6000 以下に収める"""
        assert (
            webhook_sender.send_webhook_notification("T", _long_description(), fields=_fields())
            is True
        )
        embed = mock_post.call_args.kwargs["json_payload"]["embeds"][0]
        assert embed["footer"]["text"] == "run_id: run-abc123"
        assert len(embed["fields"]) == 4
        others = 1 + 4 * (2 + 1000) + len("run_id: run-abc123")
        assert _others(embed) == others
        assert len(embed["description"]) <= _EMBED_TOTAL_LIMIT - others
        assert _embed_total(embed) <= _EMBED_TOTAL_LIMIT
        assert embed["description"].endswith("行を省略")

    def test_long_footer_is_truncated_and_counted(self):
        """2048 字を超える footer は切り詰められ、その字数の分だけ description が縮む"""
        embed = webhook_sender._fit_embed(
            {
                "title": "T",
                "description": _long_description(),
                "fields": _fields(n=2),
                "footer": {"text": "z" * 3000},
            }
        )
        footer = embed["footer"]["text"]
        assert len(footer) == _FOOTER_LIMIT
        assert footer.endswith("…")
        assert len(embed["fields"]) == 2
        others = 1 + 2 * (2 + 1000) + _FOOTER_LIMIT
        assert _others(embed) == others
        assert _EMBED_TOTAL_LIMIT - others < _DESCRIPTION_LIMIT
        assert len(embed["description"]) <= _EMBED_TOTAL_LIMIT - others
        assert _embed_total(embed) <= _EMBED_TOTAL_LIMIT
