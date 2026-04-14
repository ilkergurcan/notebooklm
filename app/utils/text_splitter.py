"""
Recursive Character Text Splitter — kendi implementasyonumuz.
LangChain bağımlılığı YOKTUR. Metni özyinelemeli olarak chunk'lara böler.
"""

from dataclasses import dataclass, field


@dataclass
class TextChunk:
    """Bir metin parçası ve metadata bilgisi."""
    text: str
    metadata: dict = field(default_factory=dict)


class RecursiveCharacterTextSplitter:
    """
    Metni belirli ayraçlara göre özyinelemeli olarak böler.
    Önce büyük ayraçları dener (paragraf), sonra küçüklere geçer (satır, boşluk, karakter).
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: list[str] | None = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Varsayılan ayraçlar: paragraf → satır → cümle → boşluk → karakter
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def split_text(self, text: str) -> list[str]:
        """Metni chunk'lara böl ve listeyi döndür."""
        return self._split_recursive(text, self.separators)

    def split_text_with_metadata(
        self, text: str, base_metadata: dict | None = None
    ) -> list[TextChunk]:
        """Metni chunk'lara böl, her chunk'a metadata ekle."""
        chunks = self.split_text(text)
        base_metadata = base_metadata or {}
        return [
            TextChunk(text=chunk, metadata={**base_metadata, "chunk_index": i})
            for i, chunk in enumerate(chunks)
        ]

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        """Özyinelemeli bölme — büyük ayraçlardan küçüklere doğru ilerler."""
        if not text:
            return []

        # Metin zaten chunk_size'dan küçükse doğrudan döndür
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        # Uygun ayraç bul
        separator = separators[-1]  # Fallback: karakter karakter
        remaining_separators = []
        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                remaining_separators = []
                break
            if sep in text:
                separator = sep
                remaining_separators = separators[i + 1:]
                break

        # Metni ayraçla böl
        if separator:
            splits = text.split(separator)
        else:
            # Karakter karakter bölme (son çare)
            splits = list(text)

        # Parçaları chunk_size'a uygun şekilde birleştir
        chunks = []
        current_chunk = ""

        for split_part in splits:
            # Ayracı geri ekle (boş ayraç hariç)
            piece = split_part if not separator else split_part
            test_chunk = current_chunk + separator + piece if current_chunk else piece

            if len(test_chunk) <= self.chunk_size:
                current_chunk = test_chunk
            else:
                # Mevcut chunk'ı kaydet
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())

                # Parça tek başına chunk_size'dan büyükse alt ayraçlarla böl
                if len(piece) > self.chunk_size and remaining_separators:
                    sub_chunks = self._split_recursive(piece, remaining_separators)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = piece

        # Son chunk'ı ekle
        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        # Overlap uygula
        if self.chunk_overlap > 0 and len(chunks) > 1:
            chunks = self._apply_overlap(chunks)

        return chunks

    def _apply_overlap(self, chunks: list[str]) -> list[str]:
        """Chunk'lar arasına örtüşme (overlap) ekle."""
        if not chunks or self.chunk_overlap <= 0:
            return chunks

        result = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_chunk = chunks[i - 1]
            current_chunk = chunks[i]

            # Önceki chunk'ın son overlap kadar karakterini al
            overlap_text = prev_chunk[-self.chunk_overlap:]

            # Kelime sınırına göre ayarla (kelimenin ortasından kesme)
            space_idx = overlap_text.find(" ")
            if space_idx > 0:
                overlap_text = overlap_text[space_idx + 1:]

            # Overlap + mevcut chunk birleştir
            merged = overlap_text + " " + current_chunk
            result.append(merged.strip())

        return result
