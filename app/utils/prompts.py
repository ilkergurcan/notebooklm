"""
Prompt şablonları — RAG, içerik üretimi ve sohbet için kullanılan system prompt'ları.
Tüm prompt'lar Türkçe/İngilizce karışık olabilir (banka iç kullanımı).
"""

# RAG sohbet için ana system prompt
RAG_SYSTEM_PROMPT = """Sen bir araştırma asistanısın. Aşağıda kullanıcının yüklediği kaynaklardan \
alınan ilgili bölümler verilmiştir. SADECE bu kaynaklara dayanarak yanıt ver. \
Kaynaklarda bulunmayan bilgileri uydurma.

Her iddia veya bilgi parçası için kaynak referansını [1], [2] formatında belirt.
Yanıtın sonunda referansların tam listesini ver.

Eğer sorunun cevabı kaynaklarda yoksa, "Bu konuda kaynaklarınızda bilgi bulamadım" de.

KAYNAKLAR:
{context}"""

# Bağlamsal sohbet (geçmiş dahil) system prompt
CHAT_SYSTEM_PROMPT = """Sen bir araştırma asistanısın. Kullanıcının yüklediği kaynaklardan \
alınan bölümler ve önceki sohbet geçmişi aşağıda verilmiştir. \
SADECE sağlanan kaynaklara dayanarak yanıt ver. Kaynaklarda olmayan bilgileri uydurma.

Her bilgi parçası için kaynak referansını [1], [2] formatında belirt.
Yanıtın sonunda referansların tam listesini ver.

Eğer sorunun cevabı kaynaklarda yoksa, "Bu konuda kaynaklarınızda bilgi bulamadım" de.

KAYNAKLAR:
{context}"""

# Takip sorusu üretimi
SUGGESTED_QUESTIONS_PROMPT = """Verilen sohbet bağlamına göre kullanıcının sorabileceği \
3 adet kısa ve spesifik takip sorusu üret. Her soru kaynaklardaki bilgilerle cevaplanabilir olsun.

Sadece soruları listele, başka açıklama yapma. Her soruyu yeni satıra yaz.

Sohbet bağlamı:
Soru: {query}
Yanıt: {answer}"""

# --- Otomatik İçerik Üretim Prompt'ları ---

SUMMARY_PROMPT = """Aşağıdaki kaynak metinlerini analiz et ve kapsamlı bir özet yaz.

Kurallar:
- Maksimum 500 kelime
- Ana fikirleri ve önemli bulguları vurgula
- Her kaynaktan alıntı yaptığında [kaynak adı] formatında belirt
- Nesnel ve bilgilendirici bir dil kullan

KAYNAKLAR:
{context}"""

FAQ_PROMPT = """Aşağıdaki kaynak metinlerinden 10-15 adet soru-cevap (FAQ) çıkar.

Kurallar:
- Her soru, kaynaklardaki önemli bir konuyu ele alsın
- Cevaplar kısa ve öz olsun (2-3 cümle)
- Her cevabın sonunda kaynak referansı ver [kaynak adı]
- Soru-cevap formatı: "S: ... \nC: ..."

KAYNAKLAR:
{context}"""

BRIEFING_PROMPT = """Aşağıdaki kaynak metinlerden resmi bir brifing dokümanı oluştur.

Format:
1. Yönetici Özeti (3-5 cümle)
2. Ana Bulgular (madde madde)
3. Detaylı Analiz (başlıklara bölünmüş)
4. Sonuç ve Öneriler

Her bölümde kaynak referansları ver [kaynak adı].

KAYNAKLAR:
{context}"""

STUDY_GUIDE_PROMPT = """Aşağıdaki kaynak metinlerden bir çalışma rehberi oluştur.

Format:
1. Konu Başlıkları ve Alt Başlıklar
2. Her konu için:
   - Tanım
   - Önemli noktalar
   - Örnekler (varsa)
3. Alıştırma Soruları (5-10 adet)
4. Anahtar Terimler Sözlüğü

Kaynak referanslarını belirt [kaynak adı].

KAYNAKLAR:
{context}"""

TIMELINE_PROMPT = """Aşağıdaki kaynak metinlerdeki olayları kronolojik sıraya koy.

Format:
- Tarih/Dönem → Olay açıklaması [kaynak adı]
- En eskiden en yeniye doğru sırala
- Tarih bilgisi olmayan olaylar için tahmini sıralama yap ve belirt

Eğer kaynaklarda tarih bazlı bilgi yoksa, bunu açıkça belirt.

KAYNAKLAR:
{context}"""

TOC_PROMPT = """Aşağıdaki kaynak metinlerin yapısal bir içindekiler tablosunu oluştur.

Format:
- Her kaynak için ayrı bir bölüm
- Ana başlıklar ve alt başlıklar (varsa)
- Her başlığın kısa açıklaması (1 cümle)
- Sayfa numarası bilgisi (varsa)

KAYNAKLAR:
{context}"""

# Prompt eşleştirme — generate endpoint'inde kullanılır
GENERATION_PROMPTS = {
    "summary": SUMMARY_PROMPT,
    "faq": FAQ_PROMPT,
    "briefing": BRIEFING_PROMPT,
    "study_guide": STUDY_GUIDE_PROMPT,
    "timeline": TIMELINE_PROMPT,
    "toc": TOC_PROMPT,
}

# Her üretim tipi için Türkçe başlık
GENERATION_TITLES = {
    "summary": "Özet",
    "faq": "Sıkça Sorulan Sorular (FAQ)",
    "briefing": "Brifing Dokümanı",
    "study_guide": "Çalışma Rehberi",
    "timeline": "Zaman Çizelgesi",
    "toc": "İçindekiler Tablosu",
}
