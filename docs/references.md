# Bibliography audit

The manuscript cites the conference or journal version of each paper and the published edition of the statistics textbook. The links below identify the records used for names, dates, venue, volume and available pagination. DOI records were checked through Crossref, except for Choo et al., whose DOI and pagination come directly from the conference page.

The online NeurIPS BibTeX records for volumes 28 and 30 leave the page field empty. We use the article bylines and the online proceedings volumes, without importing page numbers from other editions. The PDF title pages give the byline order for Dai and Khalil and the published names for Hamilton and Ying. The ICLR PDFs identify the venue and year on the first page and have no shared proceedings pagination.

| BibTeX key | Publication record |
|---|---|
| `alhourani2014optimal` | [10.1109/LWC.2014.2342736](https://doi.org/10.1109/LWC.2014.2342736) |
| `choo2022sgbs` | [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/39b9b60f0d149eabd1fff2d7c7d5afc4-Abstract-Conference.html) |
| `chu2026lightweight` | [10.1109/CISCE69494.2026.11504648](https://doi.org/10.1109/CISCE69494.2026.11504648) |
| `dorigo2005ant` | [10.1016/j.tcs.2005.05.020](https://doi.org/10.1016/j.tcs.2005.05.020) |
| `gong2018flight` | [10.1109/JSAC.2018.2864420](https://doi.org/10.1109/JSAC.2018.2864420) |
| `hamilton2017inductive` | [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html) |
| `heinzelman2002application` | [10.1109/TWC.2002.804190](https://doi.org/10.1109/TWC.2002.804190) |
| `held1962dynamic` | [10.1137/0110015](https://doi.org/10.1137/0110015) |
| `joshi2022learning` | [10.1007/s10601-022-09327-y](https://doi.org/10.1007/s10601-022-09327-y) |
| `khalil2017learning` | [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2017/hash/d9896106ca98d3d05b8cbdf4fd8b13a1-Abstract.html) |
| `kool2019attention` | [ICLR paper](https://arxiv.org/pdf/1803.08475) |
| `kwon2020pomo` | [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2020/hash/f231f2107df69eab0a3862d50018a9b2-Abstract.html) |
| `velickovic2018graph` | [ICLR paper](https://arxiv.org/pdf/1710.10903) |
| `vinyals2015pointer` | [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2015/hash/29921001f2f04bd3baee84a12e98098f-Abstract.html) |
| `wainwright2019high` | [10.1017/9781108627771](https://doi.org/10.1017/9781108627771) |
| `williams1992simple` | [10.1007/BF00992696](https://doi.org/10.1007/BF00992696) |
| `wu2024gadrl` | [10.1109/TNSM.2024.3450964](https://doi.org/10.1109/TNSM.2024.3450964) |
| `xu2019powerful` | [ICLR paper](https://arxiv.org/pdf/1810.00826) |
| `yehudai2021local` | [PMLR 139](https://proceedings.mlr.press/v139/yehudai21a.html) |
| `zeng2019energy` | [10.1109/TWC.2019.2902559](https://doi.org/10.1109/TWC.2019.2902559) |
| `zhan2018energy` | [10.1109/LWC.2017.2776922](https://doi.org/10.1109/LWC.2017.2776922) |
| `zhu2022joint` | [10.1109/JIOT.2021.3133278](https://doi.org/10.1109/JIOT.2021.3133278) |

## Changes from v5

The original bibliography contained 38 entries. We retained 20, added Held and Karp for the exact reference and Wainwright for the empirical-process argument, and removed 18. The build compares the cited keys, bibliography keys and figure filenames before packaging. A BibTeX key is an identifier, so `khalil2017learning` retains the old key even though the proceedings PDF lists Hanjun Dai first.

- Zhu, Zhan and Gong now have issue pagination and permanent identifiers. The date of the issue may differ from the year embedded in a DOI.
- The Choo et al. entry now has the DOI and pages 8760–8772. Paper titles retain protected acronyms under the Springer bibliography style.
- Conference citations use the conference year, including papers with earlier preprints. The bylines, year and available page ranges of records left out of the new manuscript were also checked. The table below keeps their provenance outside the submitted bibliography.

| Original key | Cited in v5 | Publication record | Scope or check |
|---|---|---|---|
| `bayerlein2021multi` | No | [10.1109/ojcoms.2021.3081996](https://doi.org/10.1109/ojcoms.2021.3081996) | Independent path-planning model. |
| `du2024distributed` | Yes | [10.1109/LWC.2024.3480152](https://doi.org/10.1109/LWC.2024.3480152) | Downlink planning has a different objective. |
| `hottung2022eas` | No | [ICLR 2022 paper](https://arxiv.org/pdf/2106.05126) | The reported policy weights remain fixed during inference. |
| `huang2024disgen` | No | [PMLR](https://proceedings.mlr.press/v235/huang24ac.html) | PMLR volume 235, pp. 20365–20381. Disentanglement is outside the evaluated architectures. |
| `li2017pruning` | Yes | [ICLR 2017 paper](https://arxiv.org/pdf/1608.08710) | The revised paper drops the pruned DQN comparison. |
| `li2024intelligent` | No | [10.1109/jiot.2024.3395779](https://doi.org/10.1109/jiot.2024.3395779) | Path planning in a different search setting. |
| `mnih2015human` | No | [10.1038/nature14236](https://doi.org/10.1038/nature14236) | Original list truncated after six authors. The current benchmark omits DQN. |
| `mozaffari2019tutorial` | Yes | [10.1109/COMST.2019.2902862](https://doi.org/10.1109/COMST.2019.2902862) | Broad tutorial. The publisher spells Mérouane Debbah with an accent. |
| `nazari2018reinforcement` | No | [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2018/hash/9fb4651c05b2ed70fba5afe0b039a550-Abstract.html) | The online volume 31 record has no page field. The archived entry gave 9861–9871. |
| `samir2019uav` | No | [10.1109/twc.2019.2940447](https://doi.org/10.1109/twc.2019.2940447) | The issue appeared in 2020 despite the older key and DOI. |
| `schlichtkrull2018modeling` | No | [10.1007/978-3-319-93417-4_38](https://doi.org/10.1007/978-3-319-93417-4_38) | Relational graph convolutions are outside the current comparison. |
| `tan2025intelligent` | No | [10.1109/jiot.2025.3586685](https://doi.org/10.1109/jiot.2025.3586685) | Deployment study. |
| `vanhasselt2016deep` | No | [10.1609/aaai.v30i1.10295](https://doi.org/10.1609/aaai.v30i1.10295) | The AAAI record has a DOI. The old entry gave only an arXiv number. |
| `wang2019heterogeneous` | No | [10.1145/3308558.3313562](https://doi.org/10.1145/3308558.3313562) | WWW proceedings, pp. 2022–2032. The recorded order after Bai Wang is Yanfang Ye, Peng Cui, Philip S. Yu. |
| `wu2021comprehensive` | Yes | [10.1109/JSAC.2021.3088681](https://doi.org/10.1109/JSAC.2021.3088681) | Survey of 5G and UAV applications. |
| `xiao2024robust` | No | [10.52202/079017-4285](https://doi.org/10.52202/079017-4285) | The registered proceedings pagination is 134841–134867. Our stress tests do not optimize travel-time uncertainty. |
| `zeng2017energy` | No | [10.1109/twc.2017.2688328](https://doi.org/10.1109/twc.2017.2688328) | The flight model in the simulator uses the later rotary-wing work. |
| `zhang2025aoi` | Yes | [10.1109/TWC.2025.3563426](https://doi.org/10.1109/TWC.2025.3563426) | Age of information is outside the present objective. |
