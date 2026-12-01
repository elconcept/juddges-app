# JuDDGES — pełny bezpłatny pomiar korpusu

Data: 2026-11-30. Pomiar zakończono: `2026-11-30 19:59:26 CET` (Europe/Warsaw).
**Zweryfikowano 60/60 wybranych plików źródłowych i pełną unię
2 691 850 orzeczeń. Nie wykonano płatnego embeddingu ani publikacji Releases.**

## Źródła i kompletność

Kanoniczny `JuDDGES/juddges-pl` przypięto do
`440826ddcca8e6a8d8999bd4c7711a6f98d270fc`; obejmuje 55 plików
(9 pl-court, 46 pl-nsa), 2 691 842 wiersze i 43 083 214 545 B Parquet.
`JuDDGES/pl-court-raw-enriched` przypięto do
`42b5d59239213add763bf24c785ce5f393819347`. Pełny audyt ID wszystkich
72 plików obu wersji wykazał 408 415 wspólnych ID, 29 035 wyłącznie w nowym
pl-court i osiem wyłącznie w raw, bez pustych, powtórzonych ani krzyżujących
się z NSA identyfikatorów. Dla wspólnych ID wybrano wersję kanoniczną.
Pięć wybranych plików raw dostarcza dokładnie osiem brakujących rekordów.

| Składnik unii | Dokumenty | Chunki | Jednostki Prepare/Map |
|---|---:|---:|---:|
| Kanoniczne pl-court | 437 450 | 6 415 350 | 459 |
| Kanoniczne pl-nsa | 2 254 392 | 20 827 190 | 2 255 |
| Uzupełnienie raw-only | 8 | 154 | 5 |
| **Razem** | **2 691 850** | **27 242 694** | **2 719** |

Nie porównywano równości pełnych historycznych wersji wspólnych ID; nie są one
osobnymi dokumentami. Lista plików, rewizji, rozmiarów i SHA-256 jest w
[source-files.json](source-files.json), a pełny audyt identyfikatorów w
[id-audit.json](id-audit.json).

## Dokładne liczniki tekstu i paczek

Profil: `77517eafbcb3711f75ac17235fe4d76e7d8180e468845834f7e95b9ec54cbe51`. Okna UTF-8: 1800 B, overlap 160 B, granice znaków
zachowane. Jednostka ma maksymalnie 1000 dokumentów, 20 000 chunków i 64 MiB
wejścia; granice źródeł pozostają osobne. Liczba fal po maksymalnie 200 jednostek:
**14** (13 pełnych i ostatnia z 119 jednostkami). Map ma maks. 20 runnerów, Load jednego.
Rzeczywisty czas 20–35 minut na job i limity RPM/TPM wymagają płatnego pilota.

| Licznik | Wartość |
|---|---:|
| Znaki pełnego tekstu źródłowego | 40 732 965 251 |
| Bajty UTF-8 pełnego tekstu źródłowego | 42 770 351 063 |
| Znaki wejścia po chunkowaniu, z overlapem | 44 471 325 841 |
| Znaki wejścia po odjęciu białych znaków | 38 129 135 727 |
| Bajty UTF-8 wejścia po chunkowaniu | 46 697 292 368 |
| Dokumenty z dokładnie pustą treścią | 20 |
| Sprawdzone serializacje pojedynczych dokumentów Meili | 2 691 850 |
| Największa pojedyncza serializacja Meili | 4 663 629 B |
| Limit pojedynczej serializacji Meili | 90 000 000 B |
| Suma wielkości przygotowanych Parquet dokumentów, przed usunięciem kopii pomiarowych | 29 375 466 254 B |

## Koszt

| Scenariusz dla całego korpusu | Obliczona wartość |
|---|---:|
| Online, policzone wejściowe znaki bez białych znaków | 953,23 USD |
| Prawdziwy provider batch, te same znaki, bez retry | 762,58 USD |
| Online, wszystkie wejściowe znaki jako konserwatywna podstawa | 1 111,78 USD |
| Online, wszystkie znaki + 20% rezerwy liczonej osobno dla każdej jednostki | 1 334,14 USD |
| Wykonane płatne żądania / rzeczywisty wydatek tego zadania | 0 / 0 USD |

Stawka `text-multilingual-embedding-002` wynosi 0,000025 USD / 1000 znaków
online oraz 0,000020 USD / 1000 znaków w provider batch. To taryfa znakowa,
nie tokenowa. Równoległe asynchroniczne `predict` w tym kodzie są rozliczane
online; wiersz batch jest porównaniem cen, a nie opisem zaimplementowanej ścieżki.
Wartości wynikają z pełnego pomiaru fragmentów wraz z overlapem, nie z próbki.
Nie obejmują czatu RAG ani faktury dostawcy. Dokładne liczniki oraz trzy scenariusze online są w
`local-census-measurement.json`. Porównanie prawdziwego batchu wynika z jego
licznika znaków niebiałych × 0,000020 / 1000 = 762,58271454 USD.

Cały zbiór w tym profilu Vertex przekracza skonfigurowany limit 270 USD.
Pełny płatny Map dla tego profilu pozostaje wyłączony. Publiczne ceny i pełne
liczniki są podstawą tego porównania; prywatne warunki finansowania operatora
nie są publikowane. Ten wynik nie ogranicza bezpłatnego wariantu CPU ani
osobnego pomiaru tańszych modeli.

**Zmiana overlapu nie domknie nawet hipotetycznej puli 500 USD dla tego modelu Vertex.** Z pełnego pokrycia tekstu wynika
dolna granica źródłowych znaków niebiałych:
`nonspace_input − (all_input_characters − source_text_characters)` =
**34 390 775 137**. Nawet przy zerowym overlapie i bez retry daje
to co najmniej **859,77 USD online** lub
**687,82 USD w provider batch**. To matematyczna granica
dolna, nie nowy dokładny pomiar źródłowych białych znaków. Różnica liczby
wszystkich znaków jest maksymalną liczbą niebiałych znaków dodanych przez
powtórzenia, więc można ją odjąć od wejściowego licznika niebiałych znaków.


### Tańszy kandydat do osobnego pilota

W dokumentacji Google zidentyfikowano tańszego kandydata:
wbudowany BigQuery `embeddinggemma-2` — 768 wymiarów, 8192 tokenów i
0,02 USD / milion tokenów wejścia plus obliczenia BigQuery, bez opłat
Agent Platform. Wymaga osobnego liczenia tokenów, sprawdzenia kredytu,
eksportu, jakości i latencji oraz nowego adaptera i profilu. Nie wykonano
takiego pilota ani nie potwierdzono kosztu całkowitego poniżej 500 USD.
Przekroczenie budżetu obecnego profilu Vertex nie dowodzi nieopłacalności
każdej alternatywy Google. Szczegóły: [wariant BigQuery](budget-alternative.md).


## Wartości wektorów i miejsce

`halfvec(768)` ma 1544 B wartości wraz z nagłówkiem typu; sam ciąg FP16 ma 1536 B.
Zmierzony korpus zawiera **27 242 694 chunków**: ich wartości `halfvec` zajmą
**42 062 719 536 B (42.063 GB; 39.174 GiB)** przed narzutem tabeli i indeksów. Loader wyznacza również
wektor dokumentu jako znormalizowaną sumę jego chunków. Górna granica tych
wartości to **4 156 185 520 B (4.156 GB; 3.871 GiB)**; jest to granica, ponieważ zerowa suma daje NULL.
Łączna granica wartości wektorów dokumentów i chunków wynosi
**46 218 905 056 B (46.219 GB; 43.045 GiB)**.

To nie jest rozmiar PostgreSQL ani wymagane wolne miejsce NAS-a. Tekst, JSON,
TOAST, tabele, HNSW, GIN, B-tree, WAL, tymczasowe pliki i Meilisearch mają własny
narzut. Rzeczywiste `pg_table_size`, `pg_indexes_size`, katalogi Meili i szczyt
budowy wymagają pilota na wybranym wolumenie. Nie zmierzono sumy całego JSON
Meili; sprawdzono każdy dokument i jego limit.

Względem `vector(1536)` (6152 B) wartość jest około 4× mniejsza. Rzeczywisty
upstream przechowuje `vector(1024)` (4104 B), więc oszczędność samej wartości
wynosi 2,66×. Upstreamowy HNSW już używa `halfvec(1024)` (2056 B): zmiana na
768 zmniejsza jego część wektorową o około 25%, bez takiej gwarancji dla całego
grafu. Nie zakłada się, że cały indeks zmieści się w RAM.

## Dokładnie puste rekordy

Zachowano 20 orzeczeń z oryginalnym `full_text == ""`.
Ich oryginalna treść ma zero znaków, zero bajtów i nie zawiera NUL.
Profil schema 2,
`preserve-exact-empty-zero-chunks-v1`, zachowuje ID, metadane i dokładny pusty
tekst, tworząc zero chunków i zero płatnych wywołań. Whitespace-only,
nieprawidłowe typy oraz rzeczywisty NUL nadal powodują jawny błąd.

Wiersze są numerowane od zera.

| Plik źródłowy | Wiersz | Oryginalne ID |
|---|---:|---|
| `nsa-00000` | 14532 | `/doc/25F1838607` |
| `nsa-00003` | 9868 | `/doc/C7773AB5E1` |
| `nsa-00003` | 28264 | `/doc/CBC0ED3B7C` |
| `nsa-00004` | 8785 | `/doc/C8D03BD00A` |
| `nsa-00004` | 41017 | `/doc/D88C89D512` |
| `nsa-00004` | 45737 | `/doc/108F293874` |
| `nsa-00005` | 14433 | `/doc/718FFEA43C` |
| `nsa-00005` | 49433 | `/doc/779ED2CF5C` |
| `nsa-00006` | 18485 | `/doc/084ABC53CC` |
| `nsa-00010` | 47729 | `/doc/28461747EF` |
| `nsa-00012` | 30165 | `/doc/3120F309B2` |
| `nsa-00012` | 45211 | `/doc/607B3331B5` |
| `nsa-00020` | 7974 | `/doc/34CFD4024C` |
| `nsa-00020` | 26164 | `/doc/427C4B24D0` |
| `nsa-00025` | 1826 | `/doc/35EE0C0C3E` |
| `nsa-00028` | 3021 | `/doc/637212A782` |
| `nsa-00032` | 18242 | `/doc/3E82D81F23` |
| `nsa-00038` | 15779 | `/doc/88EFC2AD65` |
| `nsa-00041` | 1304 | `/doc/6BB6D41803` |
| `nsa-00042` | 39418 | `/doc/0B1E80B5CE` |

## Pochodzenie dowodów i ich granice

To pomiar lokalny, `can_authorize_paid_map=false`. Nie jest katalogiem
opublikowanych assetów ani potwierdzeniem płatnej wektoryzacji. Po sprawdzeniu
sum i pełnych liczników robocze Parquet usuwano, zachowując ich rozmiary,
SHA-256, granice jednostek i raporty źródłowe.

Pierwsze poprawne źródła były mierzone profilem schema 1
`045a50ad214ad732ef33f689a04bf86705605fb0adbf12ab65bf669815663f8b`, który odrzucał każdy pusty tekst.
Ich niepuste treści, okna i serializacja Parquet są identyczne w schema 2;
raporty jawnie oznaczają przeliczone metadane profilu i dodatkowy zerowy licznik.
Źródła zawierające puste teksty rzeczywiście przygotowano ponownie profilem 2.
Cały niepusty plik kontrolny również przygotowano ponownie: zgadzają się bajty,
sumy Parquet, granice jednostek, liczniki oraz odtworzony hash raportu.
Indeks zawiera dokładnie jeden skuteczny wkład z każdego z 60 źródeł.

Dowody: [local-census-measurement.json](local-census-measurement.json),
[local-census-source-observations.json.gz](local-census-source-observations.json.gz).
SHA-256 drugiego pliku: `660f0dfebf06c2161933b4a9b16c68565d2f2f5301997ae1183e2774dfd5573c`. To pełne liczniki
jednostek i źródeł, z rozróżnieniem pomiarów rzeczywistych oraz równoważności
metadanych. Niezależny audyt sprawdził te sumy i koszt osobnym reduktorem;
na 1819 dokumentach i 24 101 chunkach sprawdził także granice UTF-8 i liczniki
własną implementacją. Oryginalne dane pozostają pod przypiętymi rewizjami HF.

## Źródła zewnętrzne

- [Kanoniczny korpus HF](https://huggingface.co/datasets/JuDDGES/juddges-pl/tree/440826ddcca8e6a8d8999bd4c7711a6f98d270fc/data)
- [Historyczny raw HF](https://huggingface.co/datasets/JuDDGES/pl-court-raw-enriched/tree/42b5d59239213add763bf24c785ce5f393819347/data)
- [Cennik modeli Google](https://cloud.google.com/model-garden/pricing)
- [Zakres Welcome credit](https://docs.cloud.google.com/free/docs/free-cloud-features)
- [Format halfvec](https://github.com/pgvector/pgvector#halfvec-type)
