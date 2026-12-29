import re
from typing import List

from .drama_markup import HIDDEN_MARKUP_AT_END

# Constants based on design
# Realistic speech rate: ~130 WPM = ~13 chars/second
# Larger chunks for more natural speech flow
# Max ~220 chars = ~17s = ~375 latents, under MAX_CONTINUATION_LATENTS (400)
# Leaves ~265 latents for new generation (minimum needed is ~240)
MIN_CHUNK_SIZE = 160  # ~12 seconds minimum
MAX_CHUNK_SIZE = 220  # ~17 seconds maximum
FALLBACK_SEARCH_WINDOW = 100

SENTENCE_TERMINATORS = {'.', '!', '?'}
CLAUSE_SEPARATORS = {',', ';'}
# Words that cannot end a line of their own, so a break after one is a wrapped
# line even when a capitalized name follows ("by the\nUnited States").
_DANGLING_WORD = re.compile(
    r"\b(?:the|a|an|of|and|or|but|to|in|on|at|by|for|from|with|into|as|than|that"
    r"|is|are|was|were|his|her|its|their|our|my|your|Mister|Missus|Doctor|Saint)\Z"
)
CLOSING_QUOTES = '"\'”’'
CLOSERS = CLOSING_QUOTES + ')]'


def _normalize_text(text: str) -> str:
    """
    Normalize text to match Echo-TTS's preprocessing with smart pause handling.

    Converts line breaks to pauses:
    - Paragraph breaks (2+ newlines) → period (long pause) if no punctuation
    - Single line breaks → comma (short pause) if no punctuation
    - Wrapped lines (single break continuing mid-sentence) → joined with a space
    - Preserves existing punctuation

    Text extracted from PDFs, readers or copy-paste is hard-wrapped mid-sentence,
    so treating every single newline as a pause comma-splices the whole document
    ("The mitochondrion is the primary site,\nof ATP synthesis"). A single break
    followed by a lowercase word is a wrapped line, not a pause.

    Args:
        text: Raw input text

    Returns:
        Normalized text with proper pauses
    """
    # Uniform line breaks with no stray spaces around them, so that "\r\n" and
    # whitespace-only lines still count as consecutive newlines below.
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'[^\S\n]+', ' ', text)
    text = re.sub(r' ?\n ?', '\n', text).strip()

    # Process text to handle newlines smartly
    result = []
    i = 0

    while i < len(text):
        if text[i] == '\n':
            # Count consecutive newlines
            newline_count = 0
            while i < len(text) and text[i] == '\n':
                newline_count += 1
                i += 1

            # Check if previous character was punctuation, looking past a closing
            # quote or script markup so '"Stop."' does not become '"Stop.".' and
            # a direction on its own line does not gain a full stop.
            prev_char = result[-1] if result else ''
            recent = ''.join(result[-400:])
            markup = HIDDEN_MARKUP_AT_END.search(recent)
            spoken = recent[:markup.start()] if markup else recent
            tail = spoken.rstrip(CLOSING_QUOTES)
            has_punctuation = not tail or tail[-1] in '.!?,;:…'
            # Any pause belongs to the words, so it goes in front of the markup.
            pause_at = len(result) - (len(recent) - len(spoken))
            next_char = text[i] if i < len(text) else ''

            # Wrapped line: rejoin instead of inserting a pause.
            if newline_count == 1 and (
                next_char.islower()
                or _DANGLING_WORD.search(''.join(result[-12:]))
                or (next_char in '"\'(' and text[i + 1:i + 2].islower())
            ):
                if prev_char == '-':
                    result.pop()  # de-hyphenate 'inter-\nnational'
                elif prev_char and prev_char != ' ':
                    result.append(' ')
                continue

            # Paragraph break (2+ newlines) → add period for long pause
            if newline_count >= 2:
                if not has_punctuation:
                    result.insert(pause_at, '.')
                result.append(' ')
            # Single newline → add comma for short pause
            else:
                if not has_punctuation:
                    result.insert(pause_at, ',')
                result.append(' ')
        else:
            result.append(text[i])
            i += 1

    text = ''.join(result)

    # Collapse multiple spaces into single space
    text = re.sub(r' +', ' ', text)

    # Strip leading/trailing whitespace
    text = text.strip()

    return text


def segment_text(
    text: str,
    max_chunk: int = MAX_CHUNK_SIZE,
    min_chunk: int = MIN_CHUNK_SIZE,
) -> List[str]:
    """
    Segment text into chunks suitable for Echo-TTS generation.

    The defaults are Echo's limits: 160-220 characters, about 12-17 seconds of
    audio. Engines without a 30-second cap pass larger ``max_chunk``/``min_chunk``
    so short passages are not cut into pieces.

    Splits at sentence boundaries when possible, falls back to clauses,
    then hard cuts if necessary.

    Args:
        text: Input text to segment

    Returns:
        List of text chunks, empty if there is nothing speakable
    """
    # Normalize text to match Echo-TTS's preprocessing
    # This ensures accurate character counting and proper chunk boundaries
    text = _normalize_text(text)

    # Nothing but punctuation: there is no speech in it to generate.
    if not any(ch.isalnum() for ch in text):
        return []

    if len(text) <= max_chunk:
        return [text]

    chunks = []
    pos = 0  # an index, not a shrinking copy: that is quadratic on a whole book

    while len(text) - pos > max_chunk:
        # Start at max chunk size, search backward for boundary
        split_point = _find_split_point(
            text[pos:pos + max_chunk + FALLBACK_SEARCH_WINDOW], max_chunk, min_chunk
        )

        # Extract chunk and move past it
        chunk = text[pos:pos + split_point].strip()
        if chunk:
            chunks.append(chunk)
        pos += split_point
        while pos < len(text) and text[pos].isspace():
            pos += 1

    # Add final chunk if any text remains
    if pos < len(text):
        chunks.append(text[pos:])

    return chunks


def _boundary_end(text: str, i: int) -> int | None:
    """Index just past the punctuation at ``i``, or None if it is not a boundary.

    Punctuation inside a token ("3.14", "1,250") is not a place to split. Closing
    quotes and brackets stay with the text they close.
    """
    end = i + 1
    while end < len(text) and text[end] in CLOSERS:
        end += 1
    return end if end == len(text) or text[end].isspace() else None


def _find_split_point(
    text_window: str,
    max_chunk: int = MAX_CHUNK_SIZE,
    min_chunk: int = MIN_CHUNK_SIZE,
) -> int:
    """
    Find the best split point in the text window.

    Priority:
    1. Sentence boundary (. ! ?) near target size
    2. Clause separator (, ;) near target size
    3. Word boundary (space) near target size
    4. Hard cut at max size (only if no spaces at all)

    Args:
        text_window: Text to search for split point

    Returns:
        Index to split at
    """
    # Search backward from around max_chunk for sentence terminator
    # Look in window from max_chunk down to min_chunk
    search_start = min(len(text_window), max_chunk)
    search_end = max(0, min_chunk)

    # Look for sentence boundaries (prefer closer to max_chunk)
    for i in range(search_start - 1, search_end - 1, -1):
        if text_window[i] in SENTENCE_TERMINATORS and (end := _boundary_end(text_window, i)):
            return end

    # Fall back to clause separators in same range
    for i in range(search_start - 1, search_end - 1, -1):
        if text_window[i] in CLAUSE_SEPARATORS and (end := _boundary_end(text_window, i)):
            return end

    # Fall back to word boundaries - search FORWARD to complete current word
    # This gives larger chunks that end at natural word boundaries
    for i in range(search_start, len(text_window)):
        if text_window[i] == ' ':
            return i + 1  # Split after space, next chunk starts with word

    # If no space found forward, search backward (text might end soon)
    for i in range(search_start - 1, search_end - 1, -1):
        if text_window[i] == ' ':
            return i + 1

    # Hard cut at max size (only reached if no spaces at all, e.g., "AAAA...")
    return min(max_chunk, len(text_window))
