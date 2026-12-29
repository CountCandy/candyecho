"""
Text normalization for TTS preprocessing.

Converts text patterns that TTS models struggle with into speakable forms:
- "$5M" → "5 million dollars"
- "Dr. Smith" → "Doctor Smith"
- "(important note)" → "important note" (removes parens, keeps content)

Usage:
    normalizer = TextNormalizer(level="moderate")
    result = normalizer.normalize("The cost is $5M.")
"""

import logging
import re
from typing import Literal

logger = logging.getLogger(__name__)

NormalizationLevel = Literal["moderate", "full"]

# WhisperD annotates non-speech events in parentheses -- "[S1] Hey! [S2] (sighs)
# Um, how's it going?" -- and Echo was trained on WhisperD transcriptions, so a
# parenthetical event is how delivery gets directed rather than spoken.
#
# Stripping the parentheses off one of these is the worst of both worlds: the
# model says the word "laughs" out loud. So recognized events keep their
# parentheses while ordinary parenthetical prose is still flattened.
#
# Only (laughs), (coughs) and (sighs) appear in the upstream write-ups; the rest
# are plausible neighbours in the same style and are not guaranteed to do
# anything. Treat the list as suggestions to test, not a supported vocabulary.
SOUND_TAGS = frozenset({
    "laughs", "laughter", "laughing", "chuckles", "giggles", "snickers",
    "sighs", "exhales", "inhales", "breathes", "breathing", "gasps",
    "coughs", "clears throat", "sniffs", "sneezes", "swallows",
    "groans", "grunts", "hums", "yawns", "scoffs", "snorts",
    "whispers", "whispering", "shouts", "shouting", "screams",
    "mumbles", "stammers", "sobs", "crying", "singing", "pauses",
})

_SENTINEL = "\x00SOUND{}\x00"

# An integer (optionally with thousands separators) and an optional decimal
# part. The guards leave dotted sequences such as "1.2.3" alone.
_NUMBER = re.compile(r"(?<!\d\.)\b(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\b(?!\.\d)")

# "St." is Saint before a name ("St. Louis") and Street after one ("Main St.").
_ST = re.compile(r"\bSt\.")
# Text after "St." that closes the sentence: the end of the text or paragraph,
# or a word that starts a sentence and is never a saint's name.
_ST_SENTENCE_END = re.compile(
    r"""["')\]]*(?:\s*\Z|[ \t]*\n\s*\n|\s+(?:The|He|She|It|They|We|You|I|A|An|In|On|At"""
    r"""|But|And|This|That|There|Then|When|His|Her|Their)\b)"""
)
_ST_NAME = re.compile(r"\s+(?!(?:N|S|E|W|NE|NW|SE|SW)\b)[A-Z]")
# "123 Main St. Suite 4", "42nd St. Station": a house number or an ordinal in
# front means Street even though a capitalized word follows.
_ST_ADDRESS = re.compile(
    r"\b(?:\d{1,5}\s+(?:[NSEW]\.?\s+)?(?:[A-Z][\w'-]*\s+){1,3}|\d+(?:st|nd|rd|th)\s+)\Z"
)


class TextNormalizer:
    """
    Text normalizer for TTS preprocessing.

    Supports two normalization levels:
    - "moderate": Normalize currencies, abbreviations, dates, times, measures.
                  Leaves plain numbers (e.g., "123") as-is.
    - "full": Normalize everything including plain numbers to words.
    """

    def __init__(
        self,
        level: NormalizationLevel = "moderate",
        keep_sound_tags: bool = True,
    ) -> None:
        """
        Initialize the text normalizer.

        Args:
            level: Normalization level - "moderate" or "full"
            keep_sound_tags: Keep the parentheses around recognized non-speech
                events such as "(laughs)", so Echo treats them as delivery cues
                rather than saying the word aloud. Ordinary parenthetical prose
                is still flattened either way.
        """
        if level not in ("moderate", "full"):
            raise ValueError(f"Invalid normalization level: {level}. Must be 'moderate' or 'full'.")
        self._level = level
        self._keep_sound_tags = keep_sound_tags

    @property
    def level(self) -> NormalizationLevel:
        """Current normalization level."""
        return self._level

    def normalize(self, text: str) -> str:
        """
        Normalize text for TTS processing.

        Pipeline:
        1. Expand currencies, abbreviations, etc.
        2. If level is "full", convert plain numbers to words
        3. Strip parentheses but keep content inside

        Args:
            text: Input text to normalize

        Returns:
            Normalized text ready for TTS
        """
        if not text or not text.strip():
            return text

        try:
            # Step 0: Hide recognized non-speech events so the parenthesis
            # stripper cannot turn "(laughs)" into the spoken word "laughs".
            normalized, tags = self._protect_sound_tags(text)

            # Step 1-2: Apply normalization
            normalized = self._apply_normalization(normalized)

            # Step 3: Strip parentheses but keep content
            normalized = self._strip_parentheses(normalized)

            return self._restore_sound_tags(normalized, tags)

        except Exception as e:
            logger.warning(f"Text normalization failed, returning original: {e}")
            return text

    def _protect_sound_tags(self, text: str) -> tuple[str, list[str]]:
        """Swap recognized "(laughs)"-style events for placeholders."""
        tags: list[str] = []
        if not self._keep_sound_tags or "(" not in text:
            return text, tags

        def repl(match: re.Match) -> str:
            inner = match.group(1).strip().lower()
            if inner not in SOUND_TAGS:
                return match.group(0)
            tags.append(f"({inner})")
            return _SENTINEL.format(len(tags) - 1)

        return re.sub(r"\(([^()]{1,30})\)", repl, text), tags

    def _restore_sound_tags(self, text: str, tags: list[str]) -> str:
        for i, tag in enumerate(tags):
            # Keep the event as its own beat rather than glued to a word.
            text = text.replace(_SENTINEL.format(i), tag)
        # Line breaks must survive: the segmenter turns them into pauses.
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" ([.,!?;:])", r"\1", text)
        return text.strip()

    def _apply_normalization(self, text: str) -> str:
        """
        Apply regex-based normalization.

        Handles common patterns:
        - Currency: $5, $5M, $5B, $5K
        - Common abbreviations: Dr., Mr., Mrs., Ms., etc.
        - Numbers to words (full mode only)
        """
        result = text

        # Currency with a spelled-out multiplier: $5 million, $4.5 billion.
        # Must run first so the multiplier lands after the amount rather than
        # being stranded ("$5 million" -> "5 dollars million").
        result = re.sub(
            r'\$(\d+(?:,\d{3})*(?:\.\d+)?)\s+(hundred|thousand|million|billion|trillion)\b',
            r'\1 \2 dollars',
            result,
            flags=re.IGNORECASE,
        )

        # Currency with multipliers: $5M, $5B, $5K, $5T
        result = re.sub(
            r'\$(\d+(?:,\d{3})*(?:\.\d+)?)\s*([KkMmBbTt])\b',
            self._expand_currency_multiplier,
            result
        )

        # Simple currency: $5, $123.45, $250,000 (thousands separators kept so
        # the number is read as a whole, not as "250 dollars, 000")
        result = re.sub(
            r'\$(\d+(?:,\d{3})*(?:\.\d+)?)\b',
            self._expand_simple_currency,
            result
        )

        # Common abbreviations
        abbreviations = {
            r'\bDr\.': 'Doctor',
            r'\bMr\.': 'Mister',
            r'\bMrs\.': 'Missus',
            r'\bMs\.': 'Miss',
            r'\bProf\.': 'Professor',
            r'\bJr\.': 'Junior',
            r'\bSr\.': 'Senior',
            r'\bvs\.': 'versus',
            r'\betc\.': 'etcetera',
            r'\be\.g\.': 'for example',
            r'\bi\.e\.': 'that is',
        }
        for pattern, replacement in abbreviations.items():
            result = re.sub(pattern, replacement, result)

        result = _ST.sub(self._expand_st, result)

        # Symbol expansions for TTS
        # Order matters - do these before number conversion
        result = re.sub(r'[ \t]*=[ \t]*', ' equals ', result)  # = to equals
        result = re.sub(r'[ \t]*\+[ \t]*', ' plus ', result)   # + to plus
        result = re.sub(r'&', ' and ', result)           # & to and
        result = re.sub(r'(\d+)\s*%', r'\1 percent', result)  # 50% to 50 percent
        result = re.sub(r'[ \t]*@[ \t]*', ' at ', result)      # @ to at
        # Only expand slash between pure alphabetic words, but NOT in URLs/paths
        # Require space or start-of-string before the first word to avoid URL segments
        result = re.sub(r'(?<![:/.\w])([a-zA-Z]+)/([a-zA-Z]+)(?![:/.\w])', r'\1 or \2', result)

        # Clean up extra spaces from symbol expansion
        result = re.sub(r' +', ' ', result)

        # Convert numbers to words only in full mode
        if self._level == "full":
            result = _NUMBER.sub(self._number_to_words, result)

        return result

    def _expand_currency_multiplier(self, match: re.Match) -> str:
        """Expand currency with multiplier like $5M to 5 million dollars."""
        amount = match.group(1)
        multiplier = match.group(2).upper()

        multiplier_words = {
            'K': 'thousand',
            'M': 'million',
            'B': 'billion',
            'T': 'trillion',
        }

        word = multiplier_words.get(multiplier, '')
        return f"{amount} {word} dollars"

    def _expand_simple_currency(self, match: re.Match) -> str:
        """Expand simple currency like $5 to 5 dollars."""
        amount = match.group(1)
        if '.' in amount:
            dollars, cents = amount.split('.')
            if cents == '00':
                return f"{dollars} dollars"
            return f"{dollars} dollars and {cents} cents"
        return f"{amount} dollars"

    def _expand_st(self, match: re.Match) -> str:
        """Expand "St." to Saint or Street depending on its surroundings."""
        text, start, end = match.string, match.start(), match.end()
        if _ST_SENTENCE_END.match(text, end):
            return "Street."
        if _ST_NAME.match(text, end) and not _ST_ADDRESS.search(text[max(0, start - 60):start]):
            return "Saint"
        return "Street"

    def _number_to_words(self, match: re.Match) -> str:
        """Spell out a number, reading any decimal part digit by digit.

        A bare whole number above 999 is left as digits, because it is as likely
        to be a year as a quantity. A thousands separator or a decimal part
        settles that it is a quantity.
        """
        whole, decimals = match.group(1), match.group(2)
        num = int(whole.replace(",", ""))
        if num > 999 and "," not in whole and not decimals:
            return match.group(0)
        if num >= 10 ** 15:
            return match.group(0)
        words = self._int_to_words(num)
        if decimals:
            words += " point " + " ".join(self._int_to_words(int(d)) for d in decimals)
        return words

    def _int_to_words(self, num: int) -> str:
        """Convert a non-negative integer below 10**15 to words."""
        ones = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
                'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen',
                'seventeen', 'eighteen', 'nineteen']
        tens = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety']

        if num < 20:
            return ones[num]
        if num < 100:
            head, rest = tens[num // 10], num % 10
        else:
            for scale, name in (
                (10 ** 12, 'trillion'), (10 ** 9, 'billion'), (10 ** 6, 'million'),
                (1000, 'thousand'), (100, 'hundred'),
            ):
                if num >= scale:
                    break
            head, rest = f"{self._int_to_words(num // scale)} {name}", num % scale
        return f"{head} {self._int_to_words(rest)}" if rest else head

    def _strip_parentheses(self, text: str) -> str:
        """
        Remove parentheses but keep the content inside, adding commas for speech pauses.

        "(important note)" → "important note"
        "Hello (world) there" → "Hello, world, there"

        WhisperD uses parens for non-speech events like "(coughs)",
        so we need to strip them to avoid content being skipped.
        Adding commas creates natural pauses where parentheses were.

        Only spaces and tabs around a parenthesis are absorbed, never line
        breaks, which the segmenter still needs to see.
        """
        def add_commas(match: re.Match) -> str:
            source = match.string
            before = source[match.start() - 1] if match.start() else "\n"
            after = source[match.end()] if match.end() < len(source) else "\n"
            if not match.group(1).strip():
                return " "
            if before == "\n":
                lead = ""
            else:
                lead = " " if before in "(,:;-.!?" else ", "
            tail = ", " if after.isalnum() else " "
            return f"{lead}{match.group(1)}{tail}"

        # Each pass unwraps the innermost level, so nesting resolves outward.
        result, found = text, 1
        while found:
            result, found = re.subn(r"[ \t]*\(([^()]*)\)[ \t]*", add_commas, result)
        if '(' in result and ')' in result:
            # Mismatched leftovers such as ") (".
            result = result.replace('(', '').replace(')', '')

        # Clean up any double spaces, double commas, or comma-space-comma
        result = re.sub(r',[ \t]*,', ',', result)
        result = re.sub(r' +', ' ', result)
        # Remove space before punctuation
        result = re.sub(r' ([.,!?;:])', r'\1', result)

        return result.strip()
