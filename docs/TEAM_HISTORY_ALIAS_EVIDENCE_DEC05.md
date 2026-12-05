# Team-history alias evidence — 5 December 2026

This file records why the exact normalization aliases in `match_results_report.py` were added from the private upcoming-history-gap audit. These aliases normalize labels only; they do not confirm results, change dates, relax thresholds, or override home/away orientation.

## National-team language variants

| Betclic label | Provider canonical label |
|---|---|
| Slovénie F. | Slovenia Women |
| Irlande F. | Ireland Women |
| Ouzbékistan F. | Uzbekistan Women |
| Pays-Bas F. | Netherlands Women |
| Angleterre F. | England Women |
| Afrique du Sud F. | South Africa Women |

These are French-to-English country-name translations. The women's squad marker remains in the separate squad profile and is not removed from identity checks.

## Club-name and transliteration variants

| Betclic label | Provider canonical label | Evidence |
|---|---|---|
| Racing FC Union Luxembourg | Racing Union Luxemburg | Official club identity and legal name: https://www.racing-union.lu/ |
| Renaissance Ezzmamra | Renaissance Zmamra | LNFP lists Renaissance Club Athletic Zemamra among Botola Pro clubs: https://lnfp.ma/ |
| MAT Maghrib Association Tetouan | Maghrib Association Tetouan | LNFP lists MAT as Moghreb Athletic Tétouan: https://lnfp.ma/ |
| Zalaegerszegi | Zalaegerszegi TE | Official ZTE FC club site: https://www.ztefc.hu/ |
| Bukovina Chernovtsy | Bukovyna Chernivtsi | Official Bukovyna club site: https://bukfc.com/ |
| Chernomorets Odessa | Chornomorets Odesa | Official Chornomorets club site: https://www.chornomorets.ua/ |
| Havre AC | Le Havre AC | Official HAC site: https://hac.football/fr/ ; Ligue 1 club branding identifies Havre AC as the short name. |
| Amazulu Durban | AmaZulu | Premier Soccer League club record identifies AmaZulu FC and its Durban address: https://psl.co.za/club/AmaZulu_FC?league=betway-premiership |
| Kifisias AE | AE Kifisias | Athens FA record gives the full name Athlitiki Enosi Kifisias: https://epsath.gr/somateia/somateio/?team_id=112 ; official club site: https://kifisiafc.gr/ |
| Zrinjski Mostar | HSK Zrinjski Mostar | Official club page states its short name is HŠK Zrinjski Mostar: https://hskzrinjski.ba/en/o-nama/ |

## Safeguards

- No alias is a fuzzy match. Each key is an exact normalized label.
- The matching gates (team similarity and candidate score), 12-hour date window, and home/away orientation remain unchanged.
- Women's, youth, and reserve profiles remain separate.
- The aliases only allow the model to find the correct provider team-history key; they do not create missing historical matches or fabricate results.
- Uncertain candidates remain unresolved.

## Additional exact variants — private history-gap follow-up

| Betclic label | Provider canonical label | Evidence |
|---|---|---|
| Briton Ferry | Briton Ferry Llansawel AFC | Official club history confirms the current club was formed by the merger of Briton Ferry and Llansawel; current official site: https://www.britonferryllansawelafc.com/history.php |
| Nyiregyhaza Spartacus FC | Nyiregyhaza | Hungarian Football Federation club record identifies Nyíregyháza Spartacus FC and its official club website: https://adatbank.mlsz.hu/club/63/0/29213/14/284459.html |

These are exact club-identity variants. They do not merge youth/reserve profiles or alter any matching threshold.
