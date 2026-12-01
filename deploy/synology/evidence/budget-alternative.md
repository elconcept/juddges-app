# Wariant do sprawdzenia: wbudowane embeddingi BigQuery

Stan: 2026-11-30. To wynik sprawdzenia dokumentacji, nie wdrożony adapter ani
wynik płatnego pilota. Gałąź wykonawcza obsługuje profile Vertex opisane w planie.

## Dlaczego ten wariant ma znaczenie

Pełny census wykazuje, że przygotowany profil
`text-multilingual-embedding-002` nie mieści się w deklarowanym budżecie.
Nie oznacza to, że każdy model hostowany przez Google musi go przekroczyć.
Oficjalny BigQuery oferuje wbudowane modele przez argument `model` funkcji
`AI.EMBED`. Ich wektory powstają w BigQuery i nie powodują opłat Agent Platform.

| Wariant | Wymiary i kontekst | Rozliczenie | Zastosowanie do pilota |
|---|---|---|---|
| `model => 'embeddinggemma-2'` | 768, 8192 tokenów | 0,02 USD / milion tokenów wejścia, plus obliczenia BigQuery | Kandydat do dłuższych polskich fragmentów |
| `model => 'embeddinggemma-300m'` | 768, 2048 tokenów | Obliczenia BigQuery według slotów lub przetworzonych bajtów | Dokumentacja poleca szczególnie teksty do 128 tokenów; obecny profil ma dłuższe fragmenty |
| `endpoint => 'text-multilingual-embedding-002'` | Profil obecnego kodu | Opłata BigQuery plus endpoint Agent Platform | Samo wywołanie dotychczasowego modelu przez BigQuery nie usuwa opłat za model |

Cena modelu 2: [BigQuery pricing, EmbeddingGemma 2](https://cloud.google.com/bigquery/pricing).
Składnia, parametry i rozdzielenie billingu: [AI.EMBED](https://docs.cloud.google.com/bigquery/docs/reference/standard-sql/bigqueryml-syntax-ai-embed).

## Co trzeba zmierzyć przed wyborem

1. Policz rzeczywiste tokeny nowego modelu oraz narzut powtórzeń. Przy stawce
   0,02 USD/M tokenów limit 500 USD odpowiada 25 mld tokenów samej inferencji.
   Przy 270 USD na embeddingi i 20% rezerwy granica spada do 11,25 mld tokenów,
   jeszcze przed obliczeniami, składowaniem i transferem. To progi algebraiczne,
   nie policzone tokeny korpusu.
2. Sprawdź saldo i stosowanie Welcome credit do faktycznych SKU BigQuery.
   Aktualne wyłączenie Vertex/Gemini platform nie przesądza o opłatach modelu
   wbudowanego w BigQuery; brak takiego wykluczenia nie potwierdza jeszcze
   uprawnienia konkretnego konta. [Warunki kredytu](https://docs.cloud.google.com/free/docs/free-cloud-features).
3. Zmierz koszt pełnego joba, eksportu i przechowania wyników. Limit bezpłatnych
   zapytań BigQuery nie dowodzi bezpłatności całej wektoryzacji.
4. Sprawdź jakość polskiego wyszukiwania prawniczego, cytaty i latencję
   embeddingu pojedynczego zapytania. `AI.EMBED` przyjmuje literal tekstowy,
   więc zapytania mogą pozostać poza NAS-em, ale ich opóźnienie jest niezmierzone.
5. Zapisz osobny profil i adapter dla dokumentów oraz zapytań. Model 2 nie
   przyjmuje `task_type`. Usługa obcina wejścia powyżej 8192 tokenów, więc nowy
   pipeline musi sam wcześniej wykazać brak przekroczenia; nie wolno przyjąć
   cichego obcięcia jako pełnego pokrycia tekstu.

Wbudowane modele są obecnie oznaczone Preview. Wektory modelu 2 mogą nieznacznie
różnić się między powtórnymi wywołaniami; raz zaakceptowane wyniki należy
zachować i identyfikować przez ich zapisane sumy, a nie odtwarzać przez kolejne
płatne wywołanie. Wektorów innego modelu nie wolno mieszać w istniejącym indeksie.

**Wniosek wykonawczy:** BigQuery EmbeddingGemma 2 jest wiarygodnym kandydatem
do pilota po odzyskaniu dostępu do GCP. Nie uznano go za sfinansowane wdrożenie,
nie wykonano żądania modelu i nie zmieniono nim obecnej konfiguracji.
