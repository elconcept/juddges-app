# Pełny bezpłatny pomiar polskiego korpusu JuDDGES

Zweryfikowano **2 691 850 odrębnych orzeczeń** ze wszystkich 60 wybranych plików w przypiętych rewizjach. Przy oknie 1800 bajtów UTF-8 i zakładce 160 bajtów rzeczywisty zbiór ma **27 242 694 fragmentów** w **2 719 jednostkach**, czyli 14 fal po maksymalnie 200 jednostek. Wśród nich **20 orzeczeń** ma w źródle dokładnie pusty ciąg znaków. Zachowano ich pełne ID, oryginalny pusty tekst i metadane. Każde ma zero fragmentów do osadzenia.

| Źródło | Orzeczenia | Dokładnie pusty tekst | Fragmenty | Znaki wejścia po zakładce | Jednostki |
|---|---:|---:|---:|---:|---:|
| pl-court | 437 450 | 0 | 6 415 350 | 10 611 777 926 | 459 |
| pl-nsa | 2 254 392 | 20 | 20 827 190 | 33 859 292 446 | 2 255 |
| raw-only | 8 | 0 | 154 | 255 469 | 5 |

## Tekst, koszt i rozmiar

Oryginalny tekst obejmuje 40 732 965 251 znaków Unicode oraz 42 770 351 063 bajtów UTF-8. Po chunkowaniu wejście do modelu obejmuje 44 471 325 841 znaków, 38 129 135 727 znaków niebędących odstępem oraz 46 697 292 368 bajtów UTF-8.

Przy założonej taryfie online wariantu `text-multilingual-embedding-002` 0.000025 USD/1000 znaków wariant liczony po wszystkich znakach kosztuje 1 111,78 USD, a wariant po znakach bez białych znaków 953,23 USD. Konserwatywna bramka per jednostka z 20% rezerwą wynosi **1 334,14 USD** dla całego korpusu. To przekracza limit embeddingów 270 USD. Dokładna liczba tokenów zależy od modelu. W pomiarze nie wykonano żadnego płatnego żądania i nie weryfikowano salda kredytu.

Same wartości `halfvec(768)` tabeli fragmentów przy 1544 bajtach/fragment wymagają 42 062 719 536 bajtów (42.06 GB, 39.17 GiB). Wektory agregowane na poziomie orzeczeń mogą dodać do 4 156 185 520 bajtów przy niezerowych sumach. Strony PostgreSQL, HNSW, GIN, tekst, Meili, WAL i przestrzeń robocza wymagają odrębnego pomiaru pilota. Największy rzeczywiście zserializowany dokument JSON Meili ma 4 663 629 bajtów przy limicie 90 000 000.

## Pochodzenie i zakres dowodu

Sprawdzono SHA-256 LFS, rozmiary i pozycje źródeł, następnie zapisano Zstd/Parquet, sumy kontrolne, liczniki, rzeczywistą projekcję Meili oraz raporty każdego źródła. Dla sześciu wcześniej zweryfikowanych plików ponownie sprawdzono zachowane Parquet i źródłowe raporty. Szczegółowy bezpłatny pomiar był wykonywany na najwyżej dwóch źródłach jednocześnie. Usuwano oryginały robocze i przygotowane paczki po zapisaniu dowodu. Nie opublikowano żadnego assetu Releases; te dowody nie uprawniają do płatnej fazy Map.

Dla plików poprawnych już w profilu v1 (045a50ad214ad732ef33f689a04bf86705605fb0adbf12ab65bf669815663f8b) różnica v2 to licznik dokumentów z pustym tekstem równy zeru. Granice paczek, treść i fizyczny zapis Parquet pozostają te same. Dla każdego źródła z pustym tekstem wykonano ponowne przygotowanie prawdziwych plików w profilu v2 `77517eafbcb3711f75ac17235fe4d76e7d8180e468845834f7e95b9ec54cbe51`. Dla kontroli niezależnie powtórzono v2 na pełnym niepustym źródle nsa-00034 i porównano wszystkie granice, liczniki, SHA Parquet, maksymalny rozmiar Meili oraz hash odtworzonego raportu. Dokładne pozycje i pełne ID wszystkich pustych rekordów są w `local-census-measurement.json`.

Plik `local-census-source-observations.json.gz` zawiera pomiary per źródło i per jednostkę; jego SHA-256: `660f0dfebf06c2161933b4a9b16c68565d2f2f5301997ae1183e2774dfd5573c`. Profil, hashe algorytmu, stawka oraz dokładna górna kalkulacja są w `local-census-measurement.json`.

## Odtworzenie arytmetyki

`python deploy/synology/evidence/census-method/verify_measurement.py` czyta wyłącznie małe dowody zapisane w repozytorium i wymaga tylko standardowej biblioteki Pythona. Skrypt ponownie składa raporty źródeł z per-unit liczników i sum Parquet oraz sprawdza rachunek kosztów. Kod produkcyjnego preparera i chunkera identyfikują pełne rewizje `2cbd4dbe5d23f17c53f6b062b8908570a6e93e0d` (v1) i `79c4b76d1e747ee565b16ad041cbd86d8231418f` (v2), ścieżki `scripts/corpus/core.py`, `scripts/corpus/prepare.py` oraz hashe plików w raporcie JSON.
