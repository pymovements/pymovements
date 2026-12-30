window.BENCHMARK_DATA = {
  "lastUpdate": 1798645915920,
  "repoUrl": "https://github.com/pymovements/pymovements",
  "entries": {
    "pytest-benchmark": [
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "e6304f2cd784bf90d1d47a13b5705b2457210484",
          "message": "ci: publish benchmark history as a chart on GitHub Pages (#1807)",
          "timestamp": "2026-11-12T16:19:15+01:00",
          "tree_id": "cefb2eaabca25a08598e6c03f514e76f51ffa353",
          "url": "https://github.com/pymovements/pymovements/commit/e6304f2cd784bf90d1d47a13b5705b2457210484"
        },
        "date": 1794497501289,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.792854258530703,
            "unit": "iter/sec",
            "range": "stddev: 0.006736321263423959",
            "extra": "mean: 34.73083950000273 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.2304168505079875,
            "unit": "iter/sec",
            "range": "stddev: 0.02060803536979308",
            "extra": "mean: 138.30461240000886 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.845308070364158,
            "unit": "iter/sec",
            "range": "stddev: 0.00862751049193101",
            "extra": "mean: 72.22663410000223 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.166983470685282,
            "unit": "iter/sec",
            "range": "stddev: 0.03820739786153168",
            "extra": "mean: 315.75788420001345 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.1360006287911055,
            "unit": "iter/sec",
            "range": "stddev: 0.031437980930565386",
            "extra": "mean: 140.1345167999807 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 7.732674190700837,
            "unit": "iter/sec",
            "range": "stddev: 0.017150106560641008",
            "extra": "mean: 129.3213673999844 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.4664954483881831,
            "unit": "iter/sec",
            "range": "stddev: 0.015449921191675481",
            "extra": "mean: 2.143643637800028 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.2804573785085233,
            "unit": "iter/sec",
            "range": "stddev: 0.03138565629453426",
            "extra": "mean: 3.565604175999988 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11216480514478529,
            "unit": "iter/sec",
            "range": "stddev: 0.034784600061146205",
            "extra": "mean: 8.91545256740003 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.15417661988423206,
            "unit": "iter/sec",
            "range": "stddev: 0.019204847310178113",
            "extra": "mean: 6.486067736800033 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 1.3489482554505188,
            "unit": "iter/sec",
            "range": "stddev: 0.053735936731135005",
            "extra": "mean: 741.3182796000001 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 1.3665432428678577,
            "unit": "iter/sec",
            "range": "stddev: 0.05778156808026035",
            "extra": "mean: 731.7734036000047 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 1.3150735175530082,
            "unit": "iter/sec",
            "range": "stddev: 0.039853337184417414",
            "extra": "mean: 760.413761399991 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 26.130804420525976,
            "unit": "iter/sec",
            "range": "stddev: 0.004588904498266096",
            "extra": "mean: 38.26900940005089 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 38.17943997754056,
            "unit": "iter/sec",
            "range": "stddev: 0.006320252823130045",
            "extra": "mean: 26.192107600013514 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 37.26319731839115,
            "unit": "iter/sec",
            "range": "stddev: 0.004945418861048472",
            "extra": "mean: 26.83612980001726 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 35.63820095540287,
            "unit": "iter/sec",
            "range": "stddev: 0.006298959389592569",
            "extra": "mean: 28.059777799990115 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 0.47869254935299127,
            "unit": "iter/sec",
            "range": "stddev: 0.009476926017589518",
            "extra": "mean: 2.0890235316000143 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 0.9710700788906272,
            "unit": "iter/sec",
            "range": "stddev: 0.020621877992604065",
            "extra": "mean: 1.0297917954000013 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 0.4840839385656111,
            "unit": "iter/sec",
            "range": "stddev: 0.04171033464910476",
            "extra": "mean: 2.065757444799965 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 0.9829157139395903,
            "unit": "iter/sec",
            "range": "stddev: 0.02172810377731122",
            "extra": "mean: 1.0173812319999798 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 0.4692079468681634,
            "unit": "iter/sec",
            "range": "stddev: 0.1396528325834937",
            "extra": "mean: 2.1312512004000155 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 0.9727232856317616,
            "unit": "iter/sec",
            "range": "stddev: 0.01866315816517945",
            "extra": "mean: 1.0280415970000376 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.135655342878163,
            "unit": "iter/sec",
            "range": "stddev: 0.0010644052136069126",
            "extra": "mean: 38.261906459999864 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6210834878378926,
            "unit": "iter/sec",
            "range": "stddev: 0.004630702356566502",
            "extra": "mean: 1.6100894961500045 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.17342836800745,
            "unit": "iter/sec",
            "range": "stddev: 0.007509973387087232",
            "extra": "mean: 460.1025801999526 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 144.35512006269337,
            "unit": "iter/sec",
            "range": "stddev: 0.0019245828588174236",
            "extra": "mean: 6.927360799988946 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 108.78592912304876,
            "unit": "iter/sec",
            "range": "stddev: 0.0026214579422660267",
            "extra": "mean: 9.192365300009442 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "71385469+kirthan98@users.noreply.github.com",
            "name": "kirthan98",
            "username": "kirthan98"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "51440f4980a98d455e9dfe739d42cae1bff16ce0",
          "message": "fix: require the dataclass decorator on synthetic generator subclasses (#1821)\n\nCo-authored-by: Daniel G. Krakowczyk <daniel.krakowczyk@uni-potsdam.de>",
          "timestamp": "2026-11-17T17:59:37Z",
          "tree_id": "c4db33d1d519d3440010b83b692b30cb60e673c1",
          "url": "https://github.com/pymovements/pymovements/commit/51440f4980a98d455e9dfe739d42cae1bff16ce0"
        },
        "date": 1794939065799,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.956965414721807,
            "unit": "iter/sec",
            "range": "stddev: 0.005804499993652826",
            "extra": "mean: 34.53400540001326 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.002440136813731,
            "unit": "iter/sec",
            "range": "stddev: 0.018600740079404748",
            "extra": "mean: 142.8073614999903 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 14.003744195089121,
            "unit": "iter/sec",
            "range": "stddev: 0.007189247467928578",
            "extra": "mean: 71.40947350000033 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.137863334399698,
            "unit": "iter/sec",
            "range": "stddev: 0.03902429692829722",
            "extra": "mean: 318.6881942999946 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 8.667446343912351,
            "unit": "iter/sec",
            "range": "stddev: 0.041661392218089024",
            "extra": "mean: 115.37423600001375 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.584514304679878,
            "unit": "iter/sec",
            "range": "stddev: 0.004772363079420907",
            "extra": "mean: 116.4888268000027 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.48092188800068286,
            "unit": "iter/sec",
            "range": "stddev: 0.034901813182675386",
            "extra": "mean: 2.079339753399995 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.28387301073240495,
            "unit": "iter/sec",
            "range": "stddev: 0.020442229021085563",
            "extra": "mean: 3.5227019202000065 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.1222517091801673,
            "unit": "iter/sec",
            "range": "stddev: 0.04934757932115237",
            "extra": "mean: 8.179844737600025 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.16396745202684973,
            "unit": "iter/sec",
            "range": "stddev: 0.025708840157141474",
            "extra": "mean: 6.098771357599981 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 1.2717128076743311,
            "unit": "iter/sec",
            "range": "stddev: 0.05045575880666805",
            "extra": "mean: 786.3410622000174 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 1.3187795641068585,
            "unit": "iter/sec",
            "range": "stddev: 0.04480167209700242",
            "extra": "mean: 758.2768395999892 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 1.1982694017172832,
            "unit": "iter/sec",
            "range": "stddev: 0.06089169134109978",
            "extra": "mean: 834.5368733999749 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 30.715440377872085,
            "unit": "iter/sec",
            "range": "stddev: 0.0051061220008362055",
            "extra": "mean: 32.556915600025604 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 38.70283575679431,
            "unit": "iter/sec",
            "range": "stddev: 0.00535280457571752",
            "extra": "mean: 25.837899999987712 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 38.452233908333575,
            "unit": "iter/sec",
            "range": "stddev: 0.003688738980830172",
            "extra": "mean: 26.006291399971815 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 28.653099072784496,
            "unit": "iter/sec",
            "range": "stddev: 0.006846092138196767",
            "extra": "mean: 34.90023879999171 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 0.48872944162536097,
            "unit": "iter/sec",
            "range": "stddev: 0.011230093671881344",
            "extra": "mean: 2.046121872000003 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 0.9537519508268971,
            "unit": "iter/sec",
            "range": "stddev: 0.025977421880976664",
            "extra": "mean: 1.0484906469999942 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 0.48759665453557316,
            "unit": "iter/sec",
            "range": "stddev: 0.032337994786631644",
            "extra": "mean: 2.05087543300001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 0.955159374550187,
            "unit": "iter/sec",
            "range": "stddev: 0.027039818054309536",
            "extra": "mean: 1.046945699999992 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 0.4791000419847592,
            "unit": "iter/sec",
            "range": "stddev: 0.04021854812687254",
            "extra": "mean: 2.0872467384000175 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 0.9756389239891865,
            "unit": "iter/sec",
            "range": "stddev: 0.003941066547187675",
            "extra": "mean: 1.0249693564000153 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 29.538814203910913,
            "unit": "iter/sec",
            "range": "stddev: 0.0007676970214704882",
            "extra": "mean: 33.853762479998295 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.7245558641799785,
            "unit": "iter/sec",
            "range": "stddev: 0.003461199969947703",
            "extra": "mean: 1.380155829849997 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.2529845300715334,
            "unit": "iter/sec",
            "range": "stddev: 0.010517120875983908",
            "extra": "mean: 443.85568859997875 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 140.86967896659775,
            "unit": "iter/sec",
            "range": "stddev: 0.0017368012736061105",
            "extra": "mean: 7.098759699999846 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 113.48159150968519,
            "unit": "iter/sec",
            "range": "stddev: 0.0027286036001818214",
            "extra": "mean: 8.812001900014366 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "66853113+pre-commit-ci[bot]@users.noreply.github.com",
            "name": "pre-commit-ci[bot]",
            "username": "pre-commit-ci[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "b0cdb85a7b75c82154360fcb8c9011d3aa3baedd",
          "message": "ci: pre-commit autoupdate (#1838)\n\nupdates:\n- [github.com/pappasam/toml-sort: v0.25.0 → v0.26.0](https://github.com/pappasam/toml-sort/compare/v0.25.0...v0.26.0)\n- [github.com/PyCQA/pylint: v4.1.3 → v4.1.4](https://github.com/PyCQA/pylint/compare/v4.1.3...v4.1.4)",
          "timestamp": "2026-11-17T20:50:09+01:00",
          "tree_id": "3dc6c191e9d5c9b5c9ee19ea89a32774e01ed237",
          "url": "https://github.com/pymovements/pymovements/commit/b0cdb85a7b75c82154360fcb8c9011d3aa3baedd"
        },
        "date": 1794945432662,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 45.98420384658296,
            "unit": "iter/sec",
            "range": "stddev: 0.004697075133172228",
            "extra": "mean: 21.746598099997527 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 11.483963031487116,
            "unit": "iter/sec",
            "range": "stddev: 0.013963945195883388",
            "extra": "mean: 87.07795360000432 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 19.92066305097933,
            "unit": "iter/sec",
            "range": "stddev: 0.00548660885027104",
            "extra": "mean: 50.19913230000839 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 4.54520947395772,
            "unit": "iter/sec",
            "range": "stddev: 0.023865166102537586",
            "extra": "mean: 220.01186210000014 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 10.723056676788698,
            "unit": "iter/sec",
            "range": "stddev: 0.02416030258928183",
            "extra": "mean: 93.25699100002112 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 10.207553950862998,
            "unit": "iter/sec",
            "range": "stddev: 0.016686696719195974",
            "extra": "mean: 97.96666319999758 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.8094771382868036,
            "unit": "iter/sec",
            "range": "stddev: 0.018639139623604747",
            "extra": "mean: 1.2353653397999893 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.4706227126489586,
            "unit": "iter/sec",
            "range": "stddev: 0.06850805810902234",
            "extra": "mean: 2.1248443246000077 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.2204689694245174,
            "unit": "iter/sec",
            "range": "stddev: 0.08382318841388975",
            "extra": "mean: 4.535785705400019 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.29976433775983874,
            "unit": "iter/sec",
            "range": "stddev: 0.05785676429453835",
            "extra": "mean: 3.3359538612000166 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.1098270113168804,
            "unit": "iter/sec",
            "range": "stddev: 0.040422495954174895",
            "extra": "mean: 473.9725079999971 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.1793871513728154,
            "unit": "iter/sec",
            "range": "stddev: 0.03632192664668396",
            "extra": "mean: 458.844588199986 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 1.97797787867915,
            "unit": "iter/sec",
            "range": "stddev: 0.03809999425880116",
            "extra": "mean: 505.56682699999556 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 49.82094849318493,
            "unit": "iter/sec",
            "range": "stddev: 0.0025776290432013033",
            "extra": "mean: 20.0718780000102 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 56.02558657158586,
            "unit": "iter/sec",
            "range": "stddev: 0.00399459188744595",
            "extra": "mean: 17.848987600018518 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 50.234447683761985,
            "unit": "iter/sec",
            "range": "stddev: 0.0035113942488476193",
            "extra": "mean: 19.906658599995808 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 60.881599656727545,
            "unit": "iter/sec",
            "range": "stddev: 0.002571968698081983",
            "extra": "mean: 16.425323999999364 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 0.7762807020374285,
            "unit": "iter/sec",
            "range": "stddev: 0.0217538439384056",
            "extra": "mean: 1.2881938161999869 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 1.531061644767878,
            "unit": "iter/sec",
            "range": "stddev: 0.013548942896979143",
            "extra": "mean: 653.1415657999901 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 0.7788326041149012,
            "unit": "iter/sec",
            "range": "stddev: 0.010836435365830947",
            "extra": "mean: 1.283972954800015 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 1.5379083868853665,
            "unit": "iter/sec",
            "range": "stddev: 0.006720021473337229",
            "extra": "mean: 650.233790599998 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 0.7685512573560691,
            "unit": "iter/sec",
            "range": "stddev: 0.0842456714751596",
            "extra": "mean: 1.3011493903999962 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 1.4772354965401224,
            "unit": "iter/sec",
            "range": "stddev: 0.026613967503889866",
            "extra": "mean: 676.9401373999813 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 47.913637500625306,
            "unit": "iter/sec",
            "range": "stddev: 0.0014998733809885542",
            "extra": "mean: 20.870884619998833 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.233424868060235,
            "unit": "iter/sec",
            "range": "stddev: 0.015379366620961716",
            "extra": "mean: 810.7506390500021 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 3.185971099780831,
            "unit": "iter/sec",
            "range": "stddev: 0.012244662080908193",
            "extra": "mean: 313.8760424000054 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 252.8919522418068,
            "unit": "iter/sec",
            "range": "stddev: 0.0013397027935988372",
            "extra": "mean: 3.9542579000055866 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 182.13691811335462,
            "unit": "iter/sec",
            "range": "stddev: 0.001887271096888655",
            "extra": "mean: 5.490375099998346 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "94641613+RClaudiuM@users.noreply.github.com",
            "name": "Roman Claudiu (ClaW)",
            "username": "RClaudiuM"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "8061736b6c9e4c4d475fb199836408d93122978a",
          "message": "fix: apply screen pixel axes limits only to pixel columns (#1823)",
          "timestamp": "2026-11-17T21:24:32+01:00",
          "tree_id": "998f3311325ce72ba19dfa46feb2579624dd93b6",
          "url": "https://github.com/pymovements/pymovements/commit/8061736b6c9e4c4d475fb199836408d93122978a"
        },
        "date": 1794947473828,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 49.14069992233619,
            "unit": "iter/sec",
            "range": "stddev: 0.004364527406265917",
            "extra": "mean: 20.349730499981433 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 12.284334865818666,
            "unit": "iter/sec",
            "range": "stddev: 0.013806360705121114",
            "extra": "mean: 81.40448880000122 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 20.935134743901045,
            "unit": "iter/sec",
            "range": "stddev: 0.004991658320114064",
            "extra": "mean: 47.766590099990935 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 4.508276687238976,
            "unit": "iter/sec",
            "range": "stddev: 0.04043950685470097",
            "extra": "mean: 221.81424729998866 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 11.898899996670961,
            "unit": "iter/sec",
            "range": "stddev: 0.02673488822030978",
            "extra": "mean: 84.04138199999807 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 12.498531734985546,
            "unit": "iter/sec",
            "range": "stddev: 0.012929183582942136",
            "extra": "mean: 80.00939799999287 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.8206908401571671,
            "unit": "iter/sec",
            "range": "stddev: 0.023997067621629595",
            "extra": "mean: 1.2184856355999956 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.4963004652106438,
            "unit": "iter/sec",
            "range": "stddev: 0.03366138834522293",
            "extra": "mean: 2.014908447800008 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.23397903515471755,
            "unit": "iter/sec",
            "range": "stddev: 0.05184794700031245",
            "extra": "mean: 4.273887185399985 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.32386885694191453,
            "unit": "iter/sec",
            "range": "stddev: 0.060326570847251224",
            "extra": "mean: 3.0876695259999907 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.1166185830966535,
            "unit": "iter/sec",
            "range": "stddev: 0.02397002474519477",
            "extra": "mean: 472.45167739998806 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.1406762057307365,
            "unit": "iter/sec",
            "range": "stddev: 0.0341142997506955",
            "extra": "mean: 467.14211020000675 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.1217489335937807,
            "unit": "iter/sec",
            "range": "stddev: 0.028453140697322646",
            "extra": "mean: 471.3092978000077 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 40.15086317452448,
            "unit": "iter/sec",
            "range": "stddev: 0.002254664993010041",
            "extra": "mean: 24.90606479998405 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 64.30313134000217,
            "unit": "iter/sec",
            "range": "stddev: 0.0033656876124591464",
            "extra": "mean: 15.551342200001272 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 61.48364536876288,
            "unit": "iter/sec",
            "range": "stddev: 0.0017106859510656362",
            "extra": "mean: 16.264487800003735 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 65.23486488838587,
            "unit": "iter/sec",
            "range": "stddev: 0.0034347233155523527",
            "extra": "mean: 15.329226199992263 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 0.8186166070286377,
            "unit": "iter/sec",
            "range": "stddev: 0.02837709528741657",
            "extra": "mean: 1.2215730678 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 1.593994773379071,
            "unit": "iter/sec",
            "range": "stddev: 0.019428250826875083",
            "extra": "mean: 627.3546292000219 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 0.8165874391648519,
            "unit": "iter/sec",
            "range": "stddev: 0.0382224626768802",
            "extra": "mean: 1.2246085992000189 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 1.5939307589904748,
            "unit": "iter/sec",
            "range": "stddev: 0.01640355673363725",
            "extra": "mean: 627.3798246000069 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 0.8187604775959569,
            "unit": "iter/sec",
            "range": "stddev: 0.011693804088578902",
            "extra": "mean: 1.2213584159999982 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 1.5327974843570678,
            "unit": "iter/sec",
            "range": "stddev: 0.030713608701963897",
            "extra": "mean: 652.4019058000022 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 51.53589282858695,
            "unit": "iter/sec",
            "range": "stddev: 0.0009976849480745414",
            "extra": "mean: 19.403952180009583 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.2857307494689671,
            "unit": "iter/sec",
            "range": "stddev: 0.010408674138968526",
            "extra": "mean: 777.7678183500086 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 3.2440069873483184,
            "unit": "iter/sec",
            "range": "stddev: 0.015988710546916387",
            "extra": "mean: 308.26074170000766 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 266.2565534738925,
            "unit": "iter/sec",
            "range": "stddev: 0.0013266692473627628",
            "extra": "mean: 3.7557760999789025 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 184.68579479565443,
            "unit": "iter/sec",
            "range": "stddev: 0.0018747503659659983",
            "extra": "mean: 5.4146016000117925 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49326130+cbueth@users.noreply.github.com",
            "name": "Carlson Büth",
            "username": "cbueth"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "67bf0d643733e680f7426ab1ed25068bcabfe248",
          "message": "feat: add word_column to fixation correction (#1835)",
          "timestamp": "2026-11-18T12:10:53Z",
          "tree_id": "9ef05cf52aab5370100cd8792e08f276604feb0a",
          "url": "https://github.com/pymovements/pymovements/commit/67bf0d643733e680f7426ab1ed25068bcabfe248"
        },
        "date": 1795004316552,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 37.663521025728045,
            "unit": "iter/sec",
            "range": "stddev: 0.00477926752384264",
            "extra": "mean: 26.550889899988306 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 9.080588902559546,
            "unit": "iter/sec",
            "range": "stddev: 0.013520368009984839",
            "extra": "mean: 110.1250162000099 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 17.007136153512704,
            "unit": "iter/sec",
            "range": "stddev: 0.0058453051730169205",
            "extra": "mean: 58.79884720000064 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.8579556738408325,
            "unit": "iter/sec",
            "range": "stddev: 0.023610917263891907",
            "extra": "mean: 259.20463699999914 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 8.37055337559335,
            "unit": "iter/sec",
            "range": "stddev: 0.027369642510881614",
            "extra": "mean: 119.46641459999228 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.3498401994501,
            "unit": "iter/sec",
            "range": "stddev: 0.010415042767177139",
            "extra": "mean: 106.95369960000107 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.8485022729161378,
            "unit": "iter/sec",
            "range": "stddev: 0.02008801349097616",
            "extra": "mean: 1.1785472259999892 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.48713672972231276,
            "unit": "iter/sec",
            "range": "stddev: 0.014716773664802158",
            "extra": "mean: 2.052811744600001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.18232921457174364,
            "unit": "iter/sec",
            "range": "stddev: 0.062179071150651556",
            "extra": "mean: 5.484584586999995 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.25610156643596566,
            "unit": "iter/sec",
            "range": "stddev: 0.024908249246977824",
            "extra": "mean: 3.9047008337999953 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 1.8262209130334917,
            "unit": "iter/sec",
            "range": "stddev: 0.05095122410280138",
            "extra": "mean: 547.5788788000045 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 1.8210546736406596,
            "unit": "iter/sec",
            "range": "stddev: 0.02814778815642925",
            "extra": "mean: 549.1323321999971 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 1.7597394430109266,
            "unit": "iter/sec",
            "range": "stddev: 0.02151971206749928",
            "extra": "mean: 568.2659463999926 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 32.456422254840824,
            "unit": "iter/sec",
            "range": "stddev: 0.004273216827440393",
            "extra": "mean: 30.81054319999339 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 37.582511276006706,
            "unit": "iter/sec",
            "range": "stddev: 0.004103633479376214",
            "extra": "mean: 26.608120800017332 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 43.330320605027424,
            "unit": "iter/sec",
            "range": "stddev: 0.002514259863652173",
            "extra": "mean: 23.078527600000598 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 39.7405416338392,
            "unit": "iter/sec",
            "range": "stddev: 0.0022117622716361037",
            "extra": "mean: 25.163220200010983 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 0.7072621265936805,
            "unit": "iter/sec",
            "range": "stddev: 0.055302660557716835",
            "extra": "mean: 1.4139029397999934 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 1.3994459636533128,
            "unit": "iter/sec",
            "range": "stddev: 0.01023732669127106",
            "extra": "mean: 714.5684977999849 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 0.7059020015988154,
            "unit": "iter/sec",
            "range": "stddev: 0.05656427035343189",
            "extra": "mean: 1.4166272340000092 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 1.4109178056896836,
            "unit": "iter/sec",
            "range": "stddev: 0.004719001898633014",
            "extra": "mean: 708.7585088000083 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 0.7119407067973772,
            "unit": "iter/sec",
            "range": "stddev: 0.026298160270432618",
            "extra": "mean: 1.40461135380001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 1.414517270354686,
            "unit": "iter/sec",
            "range": "stddev: 0.004768049253482779",
            "extra": "mean: 706.954959799998 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 49.79355839656251,
            "unit": "iter/sec",
            "range": "stddev: 0.0003030402397569033",
            "extra": "mean: 20.08291900000131 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.2279240569028256,
            "unit": "iter/sec",
            "range": "stddev: 0.0012641567128311745",
            "extra": "mean: 814.3826113499927 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 3.230910259057681,
            "unit": "iter/sec",
            "range": "stddev: 0.002882315504018071",
            "extra": "mean: 309.51029889999404 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 169.57459398136743,
            "unit": "iter/sec",
            "range": "stddev: 0.0017891694036873886",
            "extra": "mean: 5.897109800008593 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 140.17008237797103,
            "unit": "iter/sec",
            "range": "stddev: 0.002141827805241978",
            "extra": "mean: 7.1341899999993075 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "1c5e2a0ffc3cccf96f9f6ff4a6c8414882bd2df9",
          "message": "feat!: add durations and offset convention to `Events` (#1806)",
          "timestamp": "2026-11-18T15:25:09+01:00",
          "tree_id": "92bd6ff041fa29f50ae1ed0ed76eef31eb4d3314",
          "url": "https://github.com/pymovements/pymovements/commit/1c5e2a0ffc3cccf96f9f6ff4a6c8414882bd2df9"
        },
        "date": 1795012469612,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 35.46429976510943,
            "unit": "iter/sec",
            "range": "stddev: 0.004781264856562469",
            "extra": "mean: 28.197370500004126 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 8.252124785354173,
            "unit": "iter/sec",
            "range": "stddev: 0.014643059970704683",
            "extra": "mean: 121.18091109998659 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 16.265904069031993,
            "unit": "iter/sec",
            "range": "stddev: 0.006663516666417412",
            "extra": "mean: 61.478292000003876 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.772558075143729,
            "unit": "iter/sec",
            "range": "stddev: 0.03311387447659487",
            "extra": "mean: 265.07212880000566 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 10.037405253895198,
            "unit": "iter/sec",
            "range": "stddev: 0.025989597253397532",
            "extra": "mean: 99.62734140000293 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.705866435319116,
            "unit": "iter/sec",
            "range": "stddev: 0.010977468771806342",
            "extra": "mean: 103.03047200001174 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6176347369524018,
            "unit": "iter/sec",
            "range": "stddev: 0.024519886191562063",
            "extra": "mean: 1.6190799191999872 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.3632520829035924,
            "unit": "iter/sec",
            "range": "stddev: 0.006638158906058996",
            "extra": "mean: 2.752909197399981 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.138293741687026,
            "unit": "iter/sec",
            "range": "stddev: 0.015138520288660827",
            "extra": "mean: 7.230985204399997 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.16690091839223067,
            "unit": "iter/sec",
            "range": "stddev: 0.027899415109861093",
            "extra": "mean: 5.991578774000027 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 1.6609514340999807,
            "unit": "iter/sec",
            "range": "stddev: 0.06623101548420361",
            "extra": "mean: 602.0645633999948 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 1.6461534183110462,
            "unit": "iter/sec",
            "range": "stddev: 0.03836600396671776",
            "extra": "mean: 607.4767933999738 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 1.568144626752338,
            "unit": "iter/sec",
            "range": "stddev: 0.047476840235495185",
            "extra": "mean: 637.696283199989 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 37.133487557648536,
            "unit": "iter/sec",
            "range": "stddev: 0.0036697030352557027",
            "extra": "mean: 26.929870199978723 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 49.88449843002373,
            "unit": "iter/sec",
            "range": "stddev: 0.0030469965640353",
            "extra": "mean: 20.046307600000546 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 46.61854743714023,
            "unit": "iter/sec",
            "range": "stddev: 0.005354042986026504",
            "extra": "mean: 21.450689799985412 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 46.82005534828624,
            "unit": "iter/sec",
            "range": "stddev: 0.002872787669195223",
            "extra": "mean: 21.35836859997653 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 0.6128052894870006,
            "unit": "iter/sec",
            "range": "stddev: 0.01632217051088626",
            "extra": "mean: 1.6318397003999963 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 1.1933700275523311,
            "unit": "iter/sec",
            "range": "stddev: 0.016377543164227067",
            "extra": "mean: 837.96305999997 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 0.6233996170747962,
            "unit": "iter/sec",
            "range": "stddev: 0.024838394448468994",
            "extra": "mean: 1.6041074979999848 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 1.2081171892984581,
            "unit": "iter/sec",
            "range": "stddev: 0.006473181986144637",
            "extra": "mean: 827.7342701999714 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 0.6158300402882184,
            "unit": "iter/sec",
            "range": "stddev: 0.005750472569192788",
            "extra": "mean: 1.6238246505999996 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 1.1979607572130249,
            "unit": "iter/sec",
            "range": "stddev: 0.013866429447313536",
            "extra": "mean: 834.7518847999936 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 37.467410555931075,
            "unit": "iter/sec",
            "range": "stddev: 0.00013418457681178142",
            "extra": "mean: 26.6898615399964 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.9144047931567453,
            "unit": "iter/sec",
            "range": "stddev: 0.005356894230231424",
            "extra": "mean: 1.0936075657999993 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.909685813083019,
            "unit": "iter/sec",
            "range": "stddev: 0.0028113035321965254",
            "extra": "mean: 343.6797181000202 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 185.49603876006273,
            "unit": "iter/sec",
            "range": "stddev: 0.0014849660557850264",
            "extra": "mean: 5.390950699995756 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 143.8158418582552,
            "unit": "iter/sec",
            "range": "stddev: 0.0017734079526972916",
            "extra": "mean: 6.953336900016893 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "66d5e98debd4cbe12546394013a546b6e99ad06f",
          "message": "feat: carry the offset convention and the sampling rate in `Events.metadata` (#1827)",
          "timestamp": "2026-11-24T14:13:00+01:00",
          "tree_id": "bce5b780b32ae2789cf128cbe3031911bc8d5eff",
          "url": "https://github.com/pymovements/pymovements/commit/66d5e98debd4cbe12546394013a546b6e99ad06f"
        },
        "date": 1795526550777,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 35.70391054042445,
            "unit": "iter/sec",
            "range": "stddev: 0.004924699480253205",
            "extra": "mean: 28.00813650000009 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 8.763586544239757,
            "unit": "iter/sec",
            "range": "stddev: 0.019189925438109528",
            "extra": "mean: 114.10853250000628 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 16.99534167541984,
            "unit": "iter/sec",
            "range": "stddev: 0.007267318641643941",
            "extra": "mean: 58.83965259999968 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.640170696311144,
            "unit": "iter/sec",
            "range": "stddev: 0.03215900498375835",
            "extra": "mean: 274.7123922000071 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.723394304481102,
            "unit": "iter/sec",
            "range": "stddev: 0.03119811679385319",
            "extra": "mean: 102.84474419999015 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.770725853230664,
            "unit": "iter/sec",
            "range": "stddev: 0.011262518089293534",
            "extra": "mean: 102.34654160001355 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6118977835316433,
            "unit": "iter/sec",
            "range": "stddev: 0.03210942094858944",
            "extra": "mean: 1.634259882799995 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.3645610758277449,
            "unit": "iter/sec",
            "range": "stddev: 0.013837245140226525",
            "extra": "mean: 2.743024602199989 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.1377237076979153,
            "unit": "iter/sec",
            "range": "stddev: 0.02171765397129526",
            "extra": "mean: 7.260914019200027 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.16681948450249745,
            "unit": "iter/sec",
            "range": "stddev: 0.028652599642336976",
            "extra": "mean: 5.99450359760001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 1.611184710207674,
            "unit": "iter/sec",
            "range": "stddev: 0.0467065755712258",
            "extra": "mean: 620.6613020000077 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 1.6043344995680648,
            "unit": "iter/sec",
            "range": "stddev: 0.038819100642030535",
            "extra": "mean: 623.3114105999903 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 1.5312345134481928,
            "unit": "iter/sec",
            "range": "stddev: 0.03125738901623807",
            "extra": "mean: 653.0678294000154 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 32.91548139118958,
            "unit": "iter/sec",
            "range": "stddev: 0.00436398507317006",
            "extra": "mean: 30.38084079996679 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 47.87242771632658,
            "unit": "iter/sec",
            "range": "stddev: 0.0030327543664293026",
            "extra": "mean: 20.88885079999727 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 40.721063840013336,
            "unit": "iter/sec",
            "range": "stddev: 0.0057003043196412065",
            "extra": "mean: 24.5573152000361 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 49.92307951756793,
            "unit": "iter/sec",
            "range": "stddev: 0.002999312812516157",
            "extra": "mean: 20.030815599989182 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 0.6241960836633921,
            "unit": "iter/sec",
            "range": "stddev: 0.012338584490351242",
            "extra": "mean: 1.6020606763999923 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 1.2402021349403036,
            "unit": "iter/sec",
            "range": "stddev: 0.016239510362757253",
            "extra": "mean: 806.3201729999719 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 0.6367070696162715,
            "unit": "iter/sec",
            "range": "stddev: 0.018753801184269957",
            "extra": "mean: 1.5705809589999944 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 1.246423933702403,
            "unit": "iter/sec",
            "range": "stddev: 0.007020826464873627",
            "extra": "mean: 802.2952487999646 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 0.6211750443165405,
            "unit": "iter/sec",
            "range": "stddev: 0.030901082264987927",
            "extra": "mean: 1.6098521812000173 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 1.230086214535996,
            "unit": "iter/sec",
            "range": "stddev: 0.027630948369427415",
            "extra": "mean: 812.951147800004 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 37.377635759223836,
            "unit": "iter/sec",
            "range": "stddev: 0.0004111205460293908",
            "extra": "mean: 26.753966099988702 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.9196707339952008,
            "unit": "iter/sec",
            "range": "stddev: 0.003574057093349404",
            "extra": "mean: 1.0873456804000228 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.7033140937162807,
            "unit": "iter/sec",
            "range": "stddev: 0.02091517387907919",
            "extra": "mean: 369.9163194999983 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 179.76830992817708,
            "unit": "iter/sec",
            "range": "stddev: 0.0013694165585131407",
            "extra": "mean: 5.5627157000003535 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 131.00998479512126,
            "unit": "iter/sec",
            "range": "stddev: 0.0021412491808628347",
            "extra": "mean: 7.633005999991838 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "66853113+pre-commit-ci[bot]@users.noreply.github.com",
            "name": "pre-commit-ci[bot]",
            "username": "pre-commit-ci[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "a75c5122672f8a04fed2f7581a105f81cd614ded",
          "message": "ci: pre-commit autoupdate (#1847)\n\nupdates:\n- [github.com/kynan/nbstripout: 0.9.1 → 0.9.2](https://github.com/kynan/nbstripout/compare/0.9.1...0.9.2)",
          "timestamp": "2026-11-24T13:38:27Z",
          "tree_id": "dcb14f92f25153823571b5eccac0f64a9de7ccbb",
          "url": "https://github.com/pymovements/pymovements/commit/a75c5122672f8a04fed2f7581a105f81cd614ded"
        },
        "date": 1795528256563,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 29.4836542665044,
            "unit": "iter/sec",
            "range": "stddev: 0.0062993587982078745",
            "extra": "mean: 33.91709829999172 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.350597449284184,
            "unit": "iter/sec",
            "range": "stddev: 0.019442051436481703",
            "extra": "mean: 136.04336339998895 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 12.988156282119784,
            "unit": "iter/sec",
            "range": "stddev: 0.010893695978287233",
            "extra": "mean: 76.99322200000438 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.2008899539329603,
            "unit": "iter/sec",
            "range": "stddev: 0.039679334350847945",
            "extra": "mean: 312.4131145999854 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.715254520999526,
            "unit": "iter/sec",
            "range": "stddev: 0.036138063619312134",
            "extra": "mean: 129.61335200001258 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.084187460613975,
            "unit": "iter/sec",
            "range": "stddev: 0.006014868550404381",
            "extra": "mean: 123.6982696000041 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.48546510560786954,
            "unit": "iter/sec",
            "range": "stddev: 0.02507137235640583",
            "extra": "mean: 2.0598802847999993 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.29351169411730765,
            "unit": "iter/sec",
            "range": "stddev: 0.016332951126322534",
            "extra": "mean: 3.407019277400002 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.10072121296831428,
            "unit": "iter/sec",
            "range": "stddev: 0.02157477280355806",
            "extra": "mean: 9.928395126800035 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.12353241014670721,
            "unit": "iter/sec",
            "range": "stddev: 0.018223030196907186",
            "extra": "mean: 8.095041607400026 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 1.3518378014154666,
            "unit": "iter/sec",
            "range": "stddev: 0.05456009215998178",
            "extra": "mean: 739.7337158000255 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 1.4137635252045715,
            "unit": "iter/sec",
            "range": "stddev: 0.06235633505729249",
            "extra": "mean: 707.3318713999925 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 1.2750637460405676,
            "unit": "iter/sec",
            "range": "stddev: 0.04334453669513786",
            "extra": "mean: 784.2745142000012 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 26.76540001624422,
            "unit": "iter/sec",
            "range": "stddev: 0.003108046492712495",
            "extra": "mean: 37.36166839998987 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 35.90045727989868,
            "unit": "iter/sec",
            "range": "stddev: 0.004724235030563825",
            "extra": "mean: 27.85479840001699 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 35.62946290644464,
            "unit": "iter/sec",
            "range": "stddev: 0.0039027558946941347",
            "extra": "mean: 28.06665939999675 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 40.751306075248436,
            "unit": "iter/sec",
            "range": "stddev: 0.004891141340937574",
            "extra": "mean: 24.539090800021768 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 0.47264155220731036,
            "unit": "iter/sec",
            "range": "stddev: 0.013629181411303827",
            "extra": "mean: 2.1157682715999955 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 0.9530117815570976,
            "unit": "iter/sec",
            "range": "stddev: 0.0052593900208126295",
            "extra": "mean: 1.0493049711999674 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 0.4629659242730488,
            "unit": "iter/sec",
            "range": "stddev: 0.10454662102575549",
            "extra": "mean: 2.159986183800038 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 0.9421875642085713,
            "unit": "iter/sec",
            "range": "stddev: 0.013033448540500791",
            "extra": "mean: 1.061359795000044 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 0.4754356103185317,
            "unit": "iter/sec",
            "range": "stddev: 0.025960844870772572",
            "extra": "mean: 2.103334243999984 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 0.9506137328426758,
            "unit": "iter/sec",
            "range": "stddev: 0.02174613028609047",
            "extra": "mean: 1.051951981599973 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.951606176760937,
            "unit": "iter/sec",
            "range": "stddev: 0.0010160001344529713",
            "extra": "mean: 37.103540080006496 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6268500834950594,
            "unit": "iter/sec",
            "range": "stddev: 0.006306478768261663",
            "extra": "mean: 1.5952777646999892 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.350057033310848,
            "unit": "iter/sec",
            "range": "stddev: 0.0021051243365662105",
            "extra": "mean: 425.5215877000069 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 150.37787101843054,
            "unit": "iter/sec",
            "range": "stddev: 0.002030496838282782",
            "extra": "mean: 6.649914599984186 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 112.73164351743503,
            "unit": "iter/sec",
            "range": "stddev: 0.0026646891172137574",
            "extra": "mean: 8.87062380000998 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "6a30dc175aef437ccacba28439276c9dafc8b55b",
          "message": "fix: normalize Duration input per unit (#1859)",
          "timestamp": "2026-11-25T13:50:00Z",
          "tree_id": "607657b6426f60b5f0053560538a7def018ddafc",
          "url": "https://github.com/pymovements/pymovements/commit/6a30dc175aef437ccacba28439276c9dafc8b55b"
        },
        "date": 1795615231167,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.852177154268198,
            "unit": "iter/sec",
            "range": "stddev: 0.005796068730622354",
            "extra": "mean: 34.659429500004535 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.227451666557735,
            "unit": "iter/sec",
            "range": "stddev: 0.017614491381923662",
            "extra": "mean: 138.36135420000346 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.528832850823928,
            "unit": "iter/sec",
            "range": "stddev: 0.0065169582005922206",
            "extra": "mean: 73.9162063000208 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.1094261853382057,
            "unit": "iter/sec",
            "range": "stddev: 0.03629938119134325",
            "extra": "mean: 321.60274609999533 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 8.151594073321094,
            "unit": "iter/sec",
            "range": "stddev: 0.04413893552496496",
            "extra": "mean: 122.67539220001709 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.416401646524005,
            "unit": "iter/sec",
            "range": "stddev: 0.005507027493265739",
            "extra": "mean: 118.81562239998402 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.4919982382168881,
            "unit": "iter/sec",
            "range": "stddev: 0.022698821194977077",
            "extra": "mean: 2.0325276034000126 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.31326046360276805,
            "unit": "iter/sec",
            "range": "stddev: 0.015501966576177912",
            "extra": "mean: 3.1922317566000173 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.10053747566733356,
            "unit": "iter/sec",
            "range": "stddev: 0.055154625145006235",
            "extra": "mean: 9.946539768999969 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.12253895379265047,
            "unit": "iter/sec",
            "range": "stddev: 0.0720089100222894",
            "extra": "mean: 8.160670293400017 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.9246838514733597,
            "unit": "iter/sec",
            "range": "stddev: 0.06334634346059462",
            "extra": "mean: 341.9172979999985 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.070677962317454,
            "unit": "iter/sec",
            "range": "stddev: 0.06948377688243382",
            "extra": "mean: 325.6609818000243 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.7345328244164224,
            "unit": "iter/sec",
            "range": "stddev: 0.06434340611275281",
            "extra": "mean: 365.69317840001077 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 31.421692448007423,
            "unit": "iter/sec",
            "range": "stddev: 0.007250248856297662",
            "extra": "mean: 31.825147600011405 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 35.023181283352756,
            "unit": "iter/sec",
            "range": "stddev: 0.0048262372707892935",
            "extra": "mean: 28.552517599973726 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 39.84035047266559,
            "unit": "iter/sec",
            "range": "stddev: 0.005667471087452365",
            "extra": "mean: 25.10018080001828 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 39.316888253274215,
            "unit": "iter/sec",
            "range": "stddev: 0.0038546055199396635",
            "extra": "mean: 25.43436279997877 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.5954752097916263,
            "unit": "iter/sec",
            "range": "stddev: 0.03044848135389429",
            "extra": "mean: 278.1273521999765 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 5.364333504811172,
            "unit": "iter/sec",
            "range": "stddev: 0.004530938731095525",
            "extra": "mean: 186.41644839999572 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.909013412899918,
            "unit": "iter/sec",
            "range": "stddev: 0.011450444538706632",
            "extra": "mean: 255.81902500000524 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.828231631222759,
            "unit": "iter/sec",
            "range": "stddev: 0.008545213786196928",
            "extra": "mean: 146.45080220000182 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.8864324463739037,
            "unit": "iter/sec",
            "range": "stddev: 0.011881386464566929",
            "extra": "mean: 257.3053858000321 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.383574582553944,
            "unit": "iter/sec",
            "range": "stddev: 0.01364255542907737",
            "extra": "mean: 156.65204300000823 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 27.613248745294886,
            "unit": "iter/sec",
            "range": "stddev: 0.0007011140467228454",
            "extra": "mean: 36.21450011999741 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6543004779915291,
            "unit": "iter/sec",
            "range": "stddev: 0.00488764270371093",
            "extra": "mean: 1.5283497928499856 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.3493317107695244,
            "unit": "iter/sec",
            "range": "stddev: 0.00422362551395676",
            "extra": "mean: 425.6529614000101 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 141.026776472017,
            "unit": "iter/sec",
            "range": "stddev: 0.0019195378866023655",
            "extra": "mean: 7.090851999998904 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 101.82561516235248,
            "unit": "iter/sec",
            "range": "stddev: 0.0028137928650835017",
            "extra": "mean: 9.820711599979859 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "8b84103062bb1f988aa41a362d267d7f0863c65a",
          "message": "fix: apply EyeLink message timestamp offsets (#1805)",
          "timestamp": "2026-11-25T14:36:40Z",
          "tree_id": "857c048cfa2e3986f857ccfa3e16d25d3916513b",
          "url": "https://github.com/pymovements/pymovements/commit/8b84103062bb1f988aa41a362d267d7f0863c65a"
        },
        "date": 1795617941775,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 29.548295647657348,
            "unit": "iter/sec",
            "range": "stddev: 0.005867112177866498",
            "extra": "mean: 33.84289950000152 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.241156341906993,
            "unit": "iter/sec",
            "range": "stddev: 0.01274167812333241",
            "extra": "mean: 138.0994903000044 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.379149266698619,
            "unit": "iter/sec",
            "range": "stddev: 0.00735736652715397",
            "extra": "mean: 74.74316789999875 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.075502991332935,
            "unit": "iter/sec",
            "range": "stddev: 0.031967927091510195",
            "extra": "mean: 325.15006579999977 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.269752828243299,
            "unit": "iter/sec",
            "range": "stddev: 0.028179345110344693",
            "extra": "mean: 137.55625860001146 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 7.399220394757818,
            "unit": "iter/sec",
            "range": "stddev: 0.016812866890184835",
            "extra": "mean: 135.14937339999733 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.7222319724100232,
            "unit": "iter/sec",
            "range": "stddev: 0.016470870448560444",
            "extra": "mean: 1.3845966922000001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.4555906109670157,
            "unit": "iter/sec",
            "range": "stddev: 0.011084499852342443",
            "extra": "mean: 2.1949530476000065 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11517455927565975,
            "unit": "iter/sec",
            "range": "stddev: 0.06720475692800706",
            "extra": "mean: 8.6824729896 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.14126729160389975,
            "unit": "iter/sec",
            "range": "stddev: 0.03850739266294653",
            "extra": "mean: 7.078779444600002 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.819351262684599,
            "unit": "iter/sec",
            "range": "stddev: 0.053571378878185534",
            "extra": "mean: 354.69152539999413 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.842972922872587,
            "unit": "iter/sec",
            "range": "stddev: 0.050283472068296704",
            "extra": "mean: 351.7444685999976 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.477405552256622,
            "unit": "iter/sec",
            "range": "stddev: 0.05125642875067229",
            "extra": "mean: 403.64808219999304 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 33.98611298877901,
            "unit": "iter/sec",
            "range": "stddev: 0.0035473644215429615",
            "extra": "mean: 29.423782599974402 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 35.46765831213951,
            "unit": "iter/sec",
            "range": "stddev: 0.004445774790998384",
            "extra": "mean: 28.194700399990325 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 42.2413621588724,
            "unit": "iter/sec",
            "range": "stddev: 0.002972399849920515",
            "extra": "mean: 23.673479000012776 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 38.06744262631092,
            "unit": "iter/sec",
            "range": "stddev: 0.004697486458334624",
            "extra": "mean: 26.26916680000022 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.035453105222367,
            "unit": "iter/sec",
            "range": "stddev: 0.012628537535994392",
            "extra": "mean: 247.80364780001491 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.693999095027646,
            "unit": "iter/sec",
            "range": "stddev: 0.010071915892682333",
            "extra": "mean: 149.3875313999979 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.099009471819685,
            "unit": "iter/sec",
            "range": "stddev: 0.010124450630238193",
            "extra": "mean: 243.96137820000376 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.636089354242845,
            "unit": "iter/sec",
            "range": "stddev: 0.0047602171728629164",
            "extra": "mean: 150.69115959998953 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.134765428414445,
            "unit": "iter/sec",
            "range": "stddev: 0.019106715486103907",
            "extra": "mean: 241.85168840000415 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.453438152037269,
            "unit": "iter/sec",
            "range": "stddev: 0.008396186324747581",
            "extra": "mean: 154.956160800009 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 35.58329997790393,
            "unit": "iter/sec",
            "range": "stddev: 0.0010181923449013813",
            "extra": "mean: 28.103070839999873 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.8645106494491731,
            "unit": "iter/sec",
            "range": "stddev: 0.007319432797324798",
            "extra": "mean: 1.1567237496000247 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.5422490005783414,
            "unit": "iter/sec",
            "range": "stddev: 0.0033406078212449195",
            "extra": "mean: 393.35250000000315 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 148.32887204652604,
            "unit": "iter/sec",
            "range": "stddev: 0.0016355218177755205",
            "extra": "mean: 6.7417757999692185 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 122.34326701933298,
            "unit": "iter/sec",
            "range": "stddev: 0.00192946110723319",
            "extra": "mean: 8.173723200002314 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "df0cf2c6c0a67f42c869825d615eb1daf1980c98",
          "message": "perf: partition events by trial once for events-aware detectors in `Gaze.detect` (#1808)",
          "timestamp": "2026-11-25T14:54:18Z",
          "tree_id": "763e76955fda8ced34597ea98ec7e9303888fd1b",
          "url": "https://github.com/pymovements/pymovements/commit/df0cf2c6c0a67f42c869825d615eb1daf1980c98"
        },
        "date": 1795618990242,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 35.5648282072344,
            "unit": "iter/sec",
            "range": "stddev: 0.005046474170525194",
            "extra": "mean: 28.117667100008248 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 9.14247990010593,
            "unit": "iter/sec",
            "range": "stddev: 0.014294137727341474",
            "extra": "mean: 109.37951309998653 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 17.347669618672633,
            "unit": "iter/sec",
            "range": "stddev: 0.005020445341603923",
            "extra": "mean: 57.64463019999084 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.7964935465633776,
            "unit": "iter/sec",
            "range": "stddev: 0.03112136387729124",
            "extra": "mean: 263.4009482000067 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.435054042320118,
            "unit": "iter/sec",
            "range": "stddev: 0.03385189051368379",
            "extra": "mean: 105.98773419999361 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.696359435140742,
            "unit": "iter/sec",
            "range": "stddev: 0.020553399158957427",
            "extra": "mean: 103.1314903999828 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.666708665667933,
            "unit": "iter/sec",
            "range": "stddev: 0.02060729959393668",
            "extra": "mean: 1.4999055081999928 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.42045690090761884,
            "unit": "iter/sec",
            "range": "stddev: 0.0272713849759474",
            "extra": "mean: 2.37836505439999 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.1364243432355859,
            "unit": "iter/sec",
            "range": "stddev: 0.028228103993698912",
            "extra": "mean: 7.330070105400023 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.16384160037413345,
            "unit": "iter/sec",
            "range": "stddev: 0.02289287161722014",
            "extra": "mean: 6.103456007000011 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.16801033492618375,
            "unit": "iter/sec",
            "range": "stddev: 0.046979231736448766",
            "extra": "mean: 5.952014799799997 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.354143357760183,
            "unit": "iter/sec",
            "range": "stddev: 0.0448738726587977",
            "extra": "mean: 298.1387177999977 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.5357499950717894,
            "unit": "iter/sec",
            "range": "stddev: 0.05847651874478822",
            "extra": "mean: 282.82542640000656 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.0577636791660803,
            "unit": "iter/sec",
            "range": "stddev: 0.04755739169745655",
            "extra": "mean: 327.0363915999951 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 38.22045062111131,
            "unit": "iter/sec",
            "range": "stddev: 0.00476527395311471",
            "extra": "mean: 26.164003399992453 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 45.02177487148124,
            "unit": "iter/sec",
            "range": "stddev: 0.003341240750483927",
            "extra": "mean: 22.211474399989584 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 47.32110224174677,
            "unit": "iter/sec",
            "range": "stddev: 0.005544798491137761",
            "extra": "mean: 21.132221199991363 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 50.257510437093224,
            "unit": "iter/sec",
            "range": "stddev: 0.004095857777263407",
            "extra": "mean: 19.897523600013756 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.929686175478071,
            "unit": "iter/sec",
            "range": "stddev: 0.014670539113170924",
            "extra": "mean: 202.8526693999993 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 7.363072873023725,
            "unit": "iter/sec",
            "range": "stddev: 0.019410606950157575",
            "extra": "mean: 135.8128620000116 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.746389096212071,
            "unit": "iter/sec",
            "range": "stddev: 0.022016781752340918",
            "extra": "mean: 210.68647760000658 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.569270584711348,
            "unit": "iter/sec",
            "range": "stddev: 0.009825704747035233",
            "extra": "mean: 132.1131262000108 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.792420871504854,
            "unit": "iter/sec",
            "range": "stddev: 0.00511938438622504",
            "extra": "mean: 208.66280880001113 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 7.3116624549156555,
            "unit": "iter/sec",
            "range": "stddev: 0.010149132796698938",
            "extra": "mean: 136.76780159998998 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 37.7998592812453,
            "unit": "iter/sec",
            "range": "stddev: 0.0005715131525327692",
            "extra": "mean: 26.45512494000627 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.9294185081778554,
            "unit": "iter/sec",
            "range": "stddev: 0.00580060962704581",
            "extra": "mean: 1.0759415604500078 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.896132459909836,
            "unit": "iter/sec",
            "range": "stddev: 0.010282086765381162",
            "extra": "mean: 345.2880743000037 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 176.73550644287167,
            "unit": "iter/sec",
            "range": "stddev: 0.0015027384216164173",
            "extra": "mean: 5.658172599987665 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 135.38847258132708,
            "unit": "iter/sec",
            "range": "stddev: 0.0020245192503552016",
            "extra": "mean: 7.386153200002354 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "c6d068ae00ef3ad6288e4e30d139570acaf668da",
          "message": "feat!: detection algorithms take `sampling_rate` and compute durations at the source (#1831)",
          "timestamp": "2026-11-25T15:32:46Z",
          "tree_id": "1bcbf8d243e85347423d4915902a98004b508b71",
          "url": "https://github.com/pymovements/pymovements/commit/c6d068ae00ef3ad6288e4e30d139570acaf668da"
        },
        "date": 1795621260101,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 37.873241170467736,
            "unit": "iter/sec",
            "range": "stddev: 0.004493932838744944",
            "extra": "mean: 26.403866399999742 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 8.382933108690299,
            "unit": "iter/sec",
            "range": "stddev: 0.014185381941932005",
            "extra": "mean: 119.2899892000014 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 16.794525601349292,
            "unit": "iter/sec",
            "range": "stddev: 0.006949682693082531",
            "extra": "mean: 59.543212099998755 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.9978852082771157,
            "unit": "iter/sec",
            "range": "stddev: 0.025209763757587638",
            "extra": "mean: 250.1322444000209 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.423447901024568,
            "unit": "iter/sec",
            "range": "stddev: 0.023838864754160454",
            "extra": "mean: 106.11827120000044 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.020200900476922,
            "unit": "iter/sec",
            "range": "stddev: 0.02169593724944089",
            "extra": "mean: 110.86227579999104 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.9272589740327487,
            "unit": "iter/sec",
            "range": "stddev: 0.004583565128957665",
            "extra": "mean: 1.078447368000002 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.5921969332405924,
            "unit": "iter/sec",
            "range": "stddev: 0.006241194099536835",
            "extra": "mean: 1.6886274546000208 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.14449347029993698,
            "unit": "iter/sec",
            "range": "stddev: 0.05119133272582918",
            "extra": "mean: 6.920727960399995 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.17202563803666138,
            "unit": "iter/sec",
            "range": "stddev: 0.044396510236258145",
            "extra": "mean: 5.813086999199993 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.1724656472672417,
            "unit": "iter/sec",
            "range": "stddev: 0.033676102184906756",
            "extra": "mean: 5.798256150399993 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.5135696759306105,
            "unit": "iter/sec",
            "range": "stddev: 0.04369209633085167",
            "extra": "mean: 284.61083519999875 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.5156651054992003,
            "unit": "iter/sec",
            "range": "stddev: 0.03788322260298579",
            "extra": "mean: 284.4411995999849 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.114018864008748,
            "unit": "iter/sec",
            "range": "stddev: 0.04238587959925436",
            "extra": "mean: 321.12843360000625 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 37.46350296175789,
            "unit": "iter/sec",
            "range": "stddev: 0.006603292179835354",
            "extra": "mean: 26.692645399998582 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 41.925406166393685,
            "unit": "iter/sec",
            "range": "stddev: 0.004238396476682201",
            "extra": "mean: 23.851885800013406 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 40.04959100556756,
            "unit": "iter/sec",
            "range": "stddev: 0.002929515745459344",
            "extra": "mean: 24.969043999999485 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 50.10380958204187,
            "unit": "iter/sec",
            "range": "stddev: 0.002772676225508511",
            "extra": "mean: 19.958562199997232 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 5.2014912321662194,
            "unit": "iter/sec",
            "range": "stddev: 0.012612936283846594",
            "extra": "mean: 192.25255899999638 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 8.542520730093496,
            "unit": "iter/sec",
            "range": "stddev: 0.011848034580422565",
            "extra": "mean: 117.0614659999842 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 5.298167465916492,
            "unit": "iter/sec",
            "range": "stddev: 0.010820553048732442",
            "extra": "mean: 188.7445057999912 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 8.147995311070142,
            "unit": "iter/sec",
            "range": "stddev: 0.008540477067547998",
            "extra": "mean: 122.72957479999604 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 5.2771681763145,
            "unit": "iter/sec",
            "range": "stddev: 0.012523091675712486",
            "extra": "mean: 189.4955715999913 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 8.872798459286232,
            "unit": "iter/sec",
            "range": "stddev: 0.004438409293899792",
            "extra": "mean: 112.70401379999839 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 48.97301779478088,
            "unit": "iter/sec",
            "range": "stddev: 0.0003401397568256598",
            "extra": "mean: 20.41940735999674 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.224413619824617,
            "unit": "iter/sec",
            "range": "stddev: 0.002058542132167756",
            "extra": "mean: 816.7174750500067 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 3.3063521059699372,
            "unit": "iter/sec",
            "range": "stddev: 0.003985283984544465",
            "extra": "mean: 302.44812650001904 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 153.89457618211702,
            "unit": "iter/sec",
            "range": "stddev: 0.002405781488422386",
            "extra": "mean: 6.497954800022399 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 152.0342679157745,
            "unit": "iter/sec",
            "range": "stddev: 0.0016465849492259422",
            "extra": "mean: 6.577464500003316 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "101206178+itzzdev09@users.noreply.github.com",
            "name": "Devraj Pal",
            "username": "itzzdev09"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "2cba579d6b42a7e80ba3c612d63607317595ca57",
          "message": "fix: scale numpy pos2acc by the squared sampling rate (#1840)",
          "timestamp": "2026-11-25T16:52:48+01:00",
          "tree_id": "1e3d872c1b5293dd379d9013347ddd0b022b2cf6",
          "url": "https://github.com/pymovements/pymovements/commit/2cba579d6b42a7e80ba3c612d63607317595ca57"
        },
        "date": 1795622746137,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.75297609476719,
            "unit": "iter/sec",
            "range": "stddev: 0.005623369544878499",
            "extra": "mean: 34.77900849999287 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.106307454458758,
            "unit": "iter/sec",
            "range": "stddev: 0.01822776427501612",
            "extra": "mean: 140.7200584000293 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 14.038989730885815,
            "unit": "iter/sec",
            "range": "stddev: 0.008449588830593796",
            "extra": "mean: 71.2301966999803 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.108747737870135,
            "unit": "iter/sec",
            "range": "stddev: 0.04562304992746129",
            "extra": "mean: 321.672932100023 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.693864184704419,
            "unit": "iter/sec",
            "range": "stddev: 0.04162965136813412",
            "extra": "mean: 129.9737006000214 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 7.451884149069599,
            "unit": "iter/sec",
            "range": "stddev: 0.03335408306098441",
            "extra": "mean: 134.19424939997953 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5137947087973674,
            "unit": "iter/sec",
            "range": "stddev: 0.008181062748091937",
            "extra": "mean: 1.9463026435999837 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.33461102680095683,
            "unit": "iter/sec",
            "range": "stddev: 0.02570979289794606",
            "extra": "mean: 2.988544667999986 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.0917152595510467,
            "unit": "iter/sec",
            "range": "stddev: 0.07411292803571423",
            "extra": "mean: 10.903311018199997 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.10711741364918007,
            "unit": "iter/sec",
            "range": "stddev: 0.029158391693844214",
            "extra": "mean: 9.335550270800013 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.10904090574597859,
            "unit": "iter/sec",
            "range": "stddev: 0.03107581679971153",
            "extra": "mean: 9.170870263400024 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.7878198082899064,
            "unit": "iter/sec",
            "range": "stddev: 0.05359828072036612",
            "extra": "mean: 358.70324079999136 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.9040641923594817,
            "unit": "iter/sec",
            "range": "stddev: 0.06557174619124452",
            "extra": "mean: 344.34500540000954 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.6310488048821496,
            "unit": "iter/sec",
            "range": "stddev: 0.06383599410944504",
            "extra": "mean: 380.07656799995857 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 35.47803695932115,
            "unit": "iter/sec",
            "range": "stddev: 0.007149403131605413",
            "extra": "mean: 28.186452400018425 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 36.925802024564476,
            "unit": "iter/sec",
            "range": "stddev: 0.0037580229522579047",
            "extra": "mean: 27.081334599984075 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 30.406335921467807,
            "unit": "iter/sec",
            "range": "stddev: 0.0033211443928693415",
            "extra": "mean: 32.88788239999576 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 41.18590089971772,
            "unit": "iter/sec",
            "range": "stddev: 0.004604150007349033",
            "extra": "mean: 24.280153600011545 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.927371082583554,
            "unit": "iter/sec",
            "range": "stddev: 0.018265261612973312",
            "extra": "mean: 254.6232527999791 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.102796371112304,
            "unit": "iter/sec",
            "range": "stddev: 0.013405345703123933",
            "extra": "mean: 163.85930960002497 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.8280340853271455,
            "unit": "iter/sec",
            "range": "stddev: 0.013599293494897656",
            "extra": "mean: 261.2306937999847 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 5.725669378903401,
            "unit": "iter/sec",
            "range": "stddev: 0.008893243614666828",
            "extra": "mean: 174.6520683999961 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.954374959511781,
            "unit": "iter/sec",
            "range": "stddev: 0.01645301883387915",
            "extra": "mean: 252.88446600002317 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.418854935513077,
            "unit": "iter/sec",
            "range": "stddev: 0.011167261545437346",
            "extra": "mean: 155.7910265999908 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 28.796689705791554,
            "unit": "iter/sec",
            "range": "stddev: 0.0010306716970911525",
            "extra": "mean: 34.72621368000091 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.7031318270859425,
            "unit": "iter/sec",
            "range": "stddev: 0.006405166181657254",
            "extra": "mean: 1.4222084130999975 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.332741736343696,
            "unit": "iter/sec",
            "range": "stddev: 0.006568078845278928",
            "extra": "mean: 428.68011679997835 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 135.32230050629153,
            "unit": "iter/sec",
            "range": "stddev: 0.0019778506437887356",
            "extra": "mean: 7.389764999993531 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 102.59383478340679,
            "unit": "iter/sec",
            "range": "stddev: 0.00269059901985896",
            "extra": "mean: 9.747174400013137 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "1fab892dbebca676017f0829c359ebece4bd9b85",
          "message": "docs: add Jana Hofmann to core contributors (#1826)",
          "timestamp": "2026-11-25T17:23:34+01:00",
          "tree_id": "0875ea806cfb4b815eef6117b2e22bc563695174",
          "url": "https://github.com/pymovements/pymovements/commit/1fab892dbebca676017f0829c359ebece4bd9b85"
        },
        "date": 1795624623250,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 27.736734114328442,
            "unit": "iter/sec",
            "range": "stddev: 0.005495737729671886",
            "extra": "mean: 36.05327130000546 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.231279482531688,
            "unit": "iter/sec",
            "range": "stddev: 0.019823957566314842",
            "extra": "mean: 138.2881138000073 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.741191897711566,
            "unit": "iter/sec",
            "range": "stddev: 0.007591878219094135",
            "extra": "mean: 72.77389089999815 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.1579843032605246,
            "unit": "iter/sec",
            "range": "stddev: 0.04203721036597207",
            "extra": "mean: 316.65768539999704 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.926966385475859,
            "unit": "iter/sec",
            "range": "stddev: 0.03841307096306406",
            "extra": "mean: 126.15166400001954 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 7.908863158133668,
            "unit": "iter/sec",
            "range": "stddev: 0.016668090218358585",
            "extra": "mean: 126.44042260000104 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5204087347739288,
            "unit": "iter/sec",
            "range": "stddev: 0.009668517488020308",
            "extra": "mean: 1.9215665172000058 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.33989023851790956,
            "unit": "iter/sec",
            "range": "stddev: 0.011920585213426003",
            "extra": "mean: 2.9421262710000065 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.08488936280398696,
            "unit": "iter/sec",
            "range": "stddev: 0.06275922498531546",
            "extra": "mean: 11.780038946799982 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.09972431954011533,
            "unit": "iter/sec",
            "range": "stddev: 0.0551445328913624",
            "extra": "mean: 10.027644255799988 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.1018367995021805,
            "unit": "iter/sec",
            "range": "stddev: 0.06342254250617346",
            "extra": "mean: 9.819633029400029 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.8711374801378415,
            "unit": "iter/sec",
            "range": "stddev: 0.06189357649754922",
            "extra": "mean: 348.2940148000125 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.0584421943473017,
            "unit": "iter/sec",
            "range": "stddev: 0.061497621109238156",
            "extra": "mean: 326.9638385999997 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.543939807282378,
            "unit": "iter/sec",
            "range": "stddev: 0.06506031265184961",
            "extra": "mean: 393.09106180003255 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 32.668397076835,
            "unit": "iter/sec",
            "range": "stddev: 0.0063178917037878205",
            "extra": "mean: 30.610623399979886 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 35.751336611972526,
            "unit": "iter/sec",
            "range": "stddev: 0.004927005206291502",
            "extra": "mean: 27.97098220000862 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 36.225884736469865,
            "unit": "iter/sec",
            "range": "stddev: 0.003493254948698471",
            "extra": "mean: 27.604570799985595 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 37.71471458451589,
            "unit": "iter/sec",
            "range": "stddev: 0.004393862796558973",
            "extra": "mean: 26.514849999966827 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.8264737676340537,
            "unit": "iter/sec",
            "range": "stddev: 0.006471940042359869",
            "extra": "mean: 261.3372156000196 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.629465368714551,
            "unit": "iter/sec",
            "range": "stddev: 0.010060150213354867",
            "extra": "mean: 150.84172619999663 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.972907412635046,
            "unit": "iter/sec",
            "range": "stddev: 0.014278964644129675",
            "extra": "mean: 251.70483379997677 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.549049218073299,
            "unit": "iter/sec",
            "range": "stddev: 0.011025891352197762",
            "extra": "mean: 152.69392039997456 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.8361914988062833,
            "unit": "iter/sec",
            "range": "stddev: 0.012199593641680924",
            "extra": "mean: 260.67520360002163 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.430094107925454,
            "unit": "iter/sec",
            "range": "stddev: 0.012143847396285946",
            "extra": "mean: 155.51871919999485 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.684634605274532,
            "unit": "iter/sec",
            "range": "stddev: 0.0008825572595333397",
            "extra": "mean: 37.474749599994084 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6384488903413715,
            "unit": "iter/sec",
            "range": "stddev: 0.00500229886833602",
            "extra": "mean: 1.566296089049996 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.347576146913567,
            "unit": "iter/sec",
            "range": "stddev: 0.007338383299080699",
            "extra": "mean: 425.97127310001497 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 143.8196621094405,
            "unit": "iter/sec",
            "range": "stddev: 0.0017325011685566198",
            "extra": "mean: 6.953152200003387 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 102.84717173575865,
            "unit": "iter/sec",
            "range": "stddev: 0.0027650800309886297",
            "extra": "mean: 9.723164799993356 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "71385469+kirthan98@users.noreply.github.com",
            "name": "kirthan98",
            "username": "kirthan98"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "4c6ad9d6a3ae2003374cad6bc8ca57ed00bf8889",
          "message": "feat: add statistical sample generator (#1822)",
          "timestamp": "2026-11-25T16:44:26Z",
          "tree_id": "ca11b331b18e1c5ed9363daf6a983cd09508ba3b",
          "url": "https://github.com/pymovements/pymovements/commit/4c6ad9d6a3ae2003374cad6bc8ca57ed00bf8889"
        },
        "date": 1795625711630,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 34.518218114907576,
            "unit": "iter/sec",
            "range": "stddev: 0.004698614546858678",
            "extra": "mean: 28.970209199997043 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 8.175055544740086,
            "unit": "iter/sec",
            "range": "stddev: 0.014918413232926938",
            "extra": "mean: 122.32332790000555 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 14.790560246174358,
            "unit": "iter/sec",
            "range": "stddev: 0.007395004832128467",
            "extra": "mean: 67.61069109999767 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.470410897889266,
            "unit": "iter/sec",
            "range": "stddev: 0.03199886353901949",
            "extra": "mean: 288.1503168999984 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 8.997648496956977,
            "unit": "iter/sec",
            "range": "stddev: 0.03253224575970055",
            "extra": "mean: 111.1401495999985 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.301817849238269,
            "unit": "iter/sec",
            "range": "stddev: 0.018259473037884527",
            "extra": "mean: 107.50586780001186 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6647872631703177,
            "unit": "iter/sec",
            "range": "stddev: 0.02917443337184769",
            "extra": "mean: 1.504240612600006 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.41891781619249485,
            "unit": "iter/sec",
            "range": "stddev: 0.01580821750031949",
            "extra": "mean: 2.387103057799993 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11340029610597246,
            "unit": "iter/sec",
            "range": "stddev: 0.05492225941131566",
            "extra": "mean: 8.818319125599999 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.13547553676496688,
            "unit": "iter/sec",
            "range": "stddev: 0.04909584204152343",
            "extra": "mean: 7.381406443399999 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.13786889672759323,
            "unit": "iter/sec",
            "range": "stddev: 0.11504941573999375",
            "extra": "mean: 7.2532675878000195 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.389501083438768,
            "unit": "iter/sec",
            "range": "stddev: 0.044584429171466086",
            "extra": "mean: 295.02867100000003 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.498467719767735,
            "unit": "iter/sec",
            "range": "stddev: 0.05559345979043151",
            "extra": "mean: 285.83942459997616 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.167943435411967,
            "unit": "iter/sec",
            "range": "stddev: 0.05570321311276125",
            "extra": "mean: 315.66220180000073 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 47.232827487788406,
            "unit": "iter/sec",
            "range": "stddev: 0.003211788082538909",
            "extra": "mean: 21.17171579996011 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 46.72249063618136,
            "unit": "iter/sec",
            "range": "stddev: 0.003965629224650884",
            "extra": "mean: 21.40296860000035 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 47.88126778595076,
            "unit": "iter/sec",
            "range": "stddev: 0.00439767328734286",
            "extra": "mean: 20.884994200037 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 46.376064845476535,
            "unit": "iter/sec",
            "range": "stddev: 0.003609848504282673",
            "extra": "mean: 21.562847199993485 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.802177722286574,
            "unit": "iter/sec",
            "range": "stddev: 0.015923844844886268",
            "extra": "mean: 208.23885700003757 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 7.781060237059267,
            "unit": "iter/sec",
            "range": "stddev: 0.011050303135343722",
            "extra": "mean: 128.51719039999807 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.720545749771555,
            "unit": "iter/sec",
            "range": "stddev: 0.012417820894443748",
            "extra": "mean: 211.83991279999645 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.819039380281147,
            "unit": "iter/sec",
            "range": "stddev: 0.013283131979026367",
            "extra": "mean: 127.8929484000173 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.882291877949589,
            "unit": "iter/sec",
            "range": "stddev: 0.009636295623189935",
            "extra": "mean: 204.8218388000123 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 7.969374573332617,
            "unit": "iter/sec",
            "range": "stddev: 0.014456118147019196",
            "extra": "mean: 125.48036120001599 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 37.27607153004809,
            "unit": "iter/sec",
            "range": "stddev: 0.0007697239146919594",
            "extra": "mean: 26.82686128000114 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.9276414275620053,
            "unit": "iter/sec",
            "range": "stddev: 0.011030143751261167",
            "extra": "mean: 1.0780027392999956 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.916892224108582,
            "unit": "iter/sec",
            "range": "stddev: 0.011026754548223898",
            "extra": "mean: 342.8306303999989 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 171.7241253297969,
            "unit": "iter/sec",
            "range": "stddev: 0.001612092455301844",
            "extra": "mean: 5.823293600008128 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 125.72030347818594,
            "unit": "iter/sec",
            "range": "stddev: 0.003053357429276242",
            "extra": "mean: 7.954164700004185 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "71385469+kirthan98@users.noreply.github.com",
            "name": "kirthan98",
            "username": "kirthan98"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "11f221a2fe4acd260fd34c5e1d559e2a1c9ee0d2",
          "message": "feat: add geometrical sample generator (#1824)",
          "timestamp": "2026-11-25T18:12:34+01:00",
          "tree_id": "7ec27080574825bf4b9bdbd3e261930cc8d2ebe9",
          "url": "https://github.com/pymovements/pymovements/commit/11f221a2fe4acd260fd34c5e1d559e2a1c9ee0d2"
        },
        "date": 1795627383372,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 35.0451318392121,
            "unit": "iter/sec",
            "range": "stddev: 0.00494406599781116",
            "extra": "mean: 28.534633699996448 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.865645926588095,
            "unit": "iter/sec",
            "range": "stddev: 0.014808769898524055",
            "extra": "mean: 127.13514049999617 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 16.25015992797964,
            "unit": "iter/sec",
            "range": "stddev: 0.008581740949221825",
            "extra": "mean: 61.537855900002114 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.6126642044843162,
            "unit": "iter/sec",
            "range": "stddev: 0.03428908229048513",
            "extra": "mean: 276.8040269999972 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.27277678699671,
            "unit": "iter/sec",
            "range": "stddev: 0.028330647118966996",
            "extra": "mean: 107.84256139997979 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.887580494838,
            "unit": "iter/sec",
            "range": "stddev: 0.012570653356120488",
            "extra": "mean: 112.51656180000964 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6654768429618169,
            "unit": "iter/sec",
            "range": "stddev: 0.03521732338432273",
            "extra": "mean: 1.5026818897999987 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.42306357162017394,
            "unit": "iter/sec",
            "range": "stddev: 0.011582332789861314",
            "extra": "mean: 2.3637109576000057 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11752714046756567,
            "unit": "iter/sec",
            "range": "stddev: 0.03527958331201727",
            "extra": "mean: 8.508672941600015 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.1374871987023541,
            "unit": "iter/sec",
            "range": "stddev: 0.04905924197030896",
            "extra": "mean: 7.27340442919998 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.14021410381929236,
            "unit": "iter/sec",
            "range": "stddev: 0.01871711837519776",
            "extra": "mean: 7.131950158799986 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.4076346788706458,
            "unit": "iter/sec",
            "range": "stddev: 0.05070571923991652",
            "extra": "mean: 293.4586873999706 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.4564990903298067,
            "unit": "iter/sec",
            "range": "stddev: 0.05297902567367978",
            "extra": "mean: 289.31007180001416 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.050272139698007,
            "unit": "iter/sec",
            "range": "stddev: 0.05243664721757164",
            "extra": "mean: 327.8396006000321 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 39.23833864436556,
            "unit": "iter/sec",
            "range": "stddev: 0.006935732236860975",
            "extra": "mean: 25.48527879998801 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 46.233145244477306,
            "unit": "iter/sec",
            "range": "stddev: 0.003436321738019028",
            "extra": "mean: 21.629504000043198 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 44.36754306935609,
            "unit": "iter/sec",
            "range": "stddev: 0.00505954336440051",
            "extra": "mean: 22.538998800018817 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 49.16877771991033,
            "unit": "iter/sec",
            "range": "stddev: 0.0037545945322323814",
            "extra": "mean: 20.338109800013626 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 5.0350966122496645,
            "unit": "iter/sec",
            "range": "stddev: 0.012788030555623409",
            "extra": "mean: 198.60592100003487 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 8.386413178717303,
            "unit": "iter/sec",
            "range": "stddev: 0.003880922360504578",
            "extra": "mean: 119.24048800001401 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.628672210212058,
            "unit": "iter/sec",
            "range": "stddev: 0.02286523832844256",
            "extra": "mean: 216.0446785999966 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.966798551866899,
            "unit": "iter/sec",
            "range": "stddev: 0.00899905158145146",
            "extra": "mean: 125.5209345999674 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.806861917673933,
            "unit": "iter/sec",
            "range": "stddev: 0.004964688530093825",
            "extra": "mean: 208.03593220000494 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 7.510883006594434,
            "unit": "iter/sec",
            "range": "stddev: 0.006034015004605777",
            "extra": "mean: 133.14013800002158 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 36.911641682858175,
            "unit": "iter/sec",
            "range": "stddev: 0.00014689594375118443",
            "extra": "mean: 27.09172375999742 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.9109181023635887,
            "unit": "iter/sec",
            "range": "stddev: 0.0066066998999871705",
            "extra": "mean: 1.0977935309500026 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.8474569086717283,
            "unit": "iter/sec",
            "range": "stddev: 0.009823437568765185",
            "extra": "mean: 351.1905647999697 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 171.0511846214295,
            "unit": "iter/sec",
            "range": "stddev: 0.001393256087827042",
            "extra": "mean: 5.846203299984154 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 134.30780450478284,
            "unit": "iter/sec",
            "range": "stddev: 0.0022922025010287113",
            "extra": "mean: 7.445583699973213 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "101206178+itzzdev09@users.noreply.github.com",
            "name": "Devraj Pal",
            "username": "itzzdev09"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "a133c43f2a25519974c6125c07c54927e3bd26e4",
          "message": "fix: stop bcea returning NaN for perfectly correlated samples (#1842)",
          "timestamp": "2026-11-25T18:31:50+01:00",
          "tree_id": "d3fcca5351d9e269b10edda05450b3db4937c425",
          "url": "https://github.com/pymovements/pymovements/commit/a133c43f2a25519974c6125c07c54927e3bd26e4"
        },
        "date": 1795628524037,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 36.36914053550137,
            "unit": "iter/sec",
            "range": "stddev: 0.005058881679090799",
            "extra": "mean: 27.495838099991943 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 9.166498445378513,
            "unit": "iter/sec",
            "range": "stddev: 0.01570102220362713",
            "extra": "mean: 109.09291110000368 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 16.933838239199932,
            "unit": "iter/sec",
            "range": "stddev: 0.007595060179431283",
            "extra": "mean: 59.05335730000729 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.5797428232998656,
            "unit": "iter/sec",
            "range": "stddev: 0.028842954290547146",
            "extra": "mean: 279.34967660000325 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.530612493160689,
            "unit": "iter/sec",
            "range": "stddev: 0.028238118832722797",
            "extra": "mean: 104.92505080000001 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 10.090710828439644,
            "unit": "iter/sec",
            "range": "stddev: 0.013168165533653157",
            "extra": "mean: 99.10104619999629 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6688084156657279,
            "unit": "iter/sec",
            "range": "stddev: 0.030599625917683174",
            "extra": "mean: 1.4951964966000104 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.4274318204520514,
            "unit": "iter/sec",
            "range": "stddev: 0.010852064629074062",
            "extra": "mean: 2.3395544087999838 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.1172492086542306,
            "unit": "iter/sec",
            "range": "stddev: 0.0812053501326655",
            "extra": "mean: 8.528842211200015 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.13699892973602915,
            "unit": "iter/sec",
            "range": "stddev: 0.04125922992178468",
            "extra": "mean: 7.29932709640002 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.13933903379382773,
            "unit": "iter/sec",
            "range": "stddev: 0.03304465467525708",
            "extra": "mean: 7.176739875199973 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.4748855844750666,
            "unit": "iter/sec",
            "range": "stddev: 0.05006768014788678",
            "extra": "mean: 287.7792594000084 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.522621617296345,
            "unit": "iter/sec",
            "range": "stddev: 0.04699715442663558",
            "extra": "mean: 283.8794819999748 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.077745208011393,
            "unit": "iter/sec",
            "range": "stddev: 0.052876616348880905",
            "extra": "mean: 324.91318559996216 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 46.0551154646087,
            "unit": "iter/sec",
            "range": "stddev: 0.002650729994348004",
            "extra": "mean: 21.713114600015615 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 46.86449224851044,
            "unit": "iter/sec",
            "range": "stddev: 0.002278472262076632",
            "extra": "mean: 21.338116600031753 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 45.21101713272003,
            "unit": "iter/sec",
            "range": "stddev: 0.003176496357481892",
            "extra": "mean: 22.118502600028478 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 43.4129523115782,
            "unit": "iter/sec",
            "range": "stddev: 0.0038289948237903073",
            "extra": "mean: 23.034600200026034 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.962255230831238,
            "unit": "iter/sec",
            "range": "stddev: 0.015223626816287925",
            "extra": "mean: 201.52127479998398 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 8.037182656024187,
            "unit": "iter/sec",
            "range": "stddev: 0.008568379314115008",
            "extra": "mean: 124.42170879996866 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.5804894181492815,
            "unit": "iter/sec",
            "range": "stddev: 0.02516181444954403",
            "extra": "mean: 218.31728199997542 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.5950246342501515,
            "unit": "iter/sec",
            "range": "stddev: 0.008772779299671732",
            "extra": "mean: 131.66514239999287 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.908287831992457,
            "unit": "iter/sec",
            "range": "stddev: 0.009441765668353962",
            "extra": "mean: 203.73703299997032 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 7.8388134146086035,
            "unit": "iter/sec",
            "range": "stddev: 0.009987068962731127",
            "extra": "mean: 127.57032819997677 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 37.657796721861615,
            "unit": "iter/sec",
            "range": "stddev: 0.00013415581442750542",
            "extra": "mean: 26.554925860000367 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.9168346990380535,
            "unit": "iter/sec",
            "range": "stddev: 0.005083717164679102",
            "extra": "mean: 1.0907091551500003 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.8851315471328336,
            "unit": "iter/sec",
            "range": "stddev: 0.005619048553651042",
            "extra": "mean: 346.60464650000904 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 173.94116144490704,
            "unit": "iter/sec",
            "range": "stddev: 0.001413932314709892",
            "extra": "mean: 5.749070500007747 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 129.2480806787235,
            "unit": "iter/sec",
            "range": "stddev: 0.0022711388566625367",
            "extra": "mean: 7.737058800012164 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "101206178+itzzdev09@users.noreply.github.com",
            "name": "Devraj Pal",
            "username": "itzzdev09"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "1b207bde6cb03cef2e365f185794f7c19b8865b4",
          "message": "fix: leave missing samples out of the bcea sample count (#1841)",
          "timestamp": "2026-11-25T18:56:13+01:00",
          "tree_id": "407c122e8a4b538827f3e1bd6ef582becc779c70",
          "url": "https://github.com/pymovements/pymovements/commit/1b207bde6cb03cef2e365f185794f7c19b8865b4"
        },
        "date": 1795630002297,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 35.5321966579064,
            "unit": "iter/sec",
            "range": "stddev: 0.005072978036327261",
            "extra": "mean: 28.14348939998581 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 8.917256131183304,
            "unit": "iter/sec",
            "range": "stddev: 0.014440008902122516",
            "extra": "mean: 112.14211919999002 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 17.10720786251611,
            "unit": "iter/sec",
            "range": "stddev: 0.004914449919809445",
            "extra": "mean: 58.45489270000144 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.6853875052472884,
            "unit": "iter/sec",
            "range": "stddev: 0.03342927260242271",
            "extra": "mean: 271.34188699999413 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.034127676656524,
            "unit": "iter/sec",
            "range": "stddev: 0.03323547573582859",
            "extra": "mean: 110.69137339999315 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.905769112797984,
            "unit": "iter/sec",
            "range": "stddev: 0.022660985384981524",
            "extra": "mean: 100.9512728000118 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6664821875074184,
            "unit": "iter/sec",
            "range": "stddev: 0.03596050740843187",
            "extra": "mean: 1.500415192999992 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.41922116825240785,
            "unit": "iter/sec",
            "range": "stddev: 0.013908236653309527",
            "extra": "mean: 2.385375729399982 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11697797550143434,
            "unit": "iter/sec",
            "range": "stddev: 0.07204130960894477",
            "extra": "mean: 8.548617769400005 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.13694361491952853,
            "unit": "iter/sec",
            "range": "stddev: 0.05321477456610647",
            "extra": "mean: 7.302275470000007 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.1395767209731219,
            "unit": "iter/sec",
            "range": "stddev: 0.04055846895927364",
            "extra": "mean: 7.164518502999999 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.3001440442911147,
            "unit": "iter/sec",
            "range": "stddev: 0.05582008159574453",
            "extra": "mean: 303.0170764000104 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.4802961322164543,
            "unit": "iter/sec",
            "range": "stddev: 0.04922125775176649",
            "extra": "mean: 287.3318712000355 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.122396331274258,
            "unit": "iter/sec",
            "range": "stddev: 0.052958013314360404",
            "extra": "mean: 320.26683799999773 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 45.006404411260434,
            "unit": "iter/sec",
            "range": "stddev: 0.005200776521656356",
            "extra": "mean: 22.2190600000431 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 45.178935057687184,
            "unit": "iter/sec",
            "range": "stddev: 0.0030377170087146784",
            "extra": "mean: 22.134209199998622 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 41.146677924597455,
            "unit": "iter/sec",
            "range": "stddev: 0.0040933069957194935",
            "extra": "mean: 24.303298600011658 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 48.08118935779949,
            "unit": "iter/sec",
            "range": "stddev: 0.0032206563377147604",
            "extra": "mean: 20.798154400017665 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.7256194083195115,
            "unit": "iter/sec",
            "range": "stddev: 0.010574164249374818",
            "extra": "mean: 211.61247099998945 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 7.771838675101157,
            "unit": "iter/sec",
            "range": "stddev: 0.009644540336832184",
            "extra": "mean: 128.6696806000009 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.788108694518708,
            "unit": "iter/sec",
            "range": "stddev: 0.009870411640446199",
            "extra": "mean: 208.8507307999862 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.388385729230215,
            "unit": "iter/sec",
            "range": "stddev: 0.009678135986884391",
            "extra": "mean: 135.34756260000904 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 5.052536568284538,
            "unit": "iter/sec",
            "range": "stddev: 0.014427240003812137",
            "extra": "mean: 197.9203883999844 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 7.616857689764944,
            "unit": "iter/sec",
            "range": "stddev: 0.006820592296403322",
            "extra": "mean: 131.28773579999233 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 36.39970622234664,
            "unit": "iter/sec",
            "range": "stddev: 0.000808024683460196",
            "extra": "mean: 27.47274919999427 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.9087869894064601,
            "unit": "iter/sec",
            "range": "stddev: 0.0069703919876596",
            "extra": "mean: 1.100367865800007 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.810493058349531,
            "unit": "iter/sec",
            "range": "stddev: 0.004982639859317303",
            "extra": "mean: 355.8094537999864 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 175.6804159607787,
            "unit": "iter/sec",
            "range": "stddev: 0.0015625599664970495",
            "extra": "mean: 5.69215409999515 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 132.4756137897261,
            "unit": "iter/sec",
            "range": "stddev: 0.002221588750883674",
            "extra": "mean: 7.548559099996055 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "101206178+itzzdev09@users.noreply.github.com",
            "name": "Devraj Pal",
            "username": "itzzdev09"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "48228f789e2b4dcd7cbb51b9fca778d6e23f5e15",
          "message": "fix: end idt fixations at the last sample within the dispersion threshold (#1857)",
          "timestamp": "2026-11-25T19:21:58+01:00",
          "tree_id": "b44f680278dff24fa082e1e42373ca56342f0dc3",
          "url": "https://github.com/pymovements/pymovements/commit/48228f789e2b4dcd7cbb51b9fca778d6e23f5e15"
        },
        "date": 1795631868803,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.119321856551128,
            "unit": "iter/sec",
            "range": "stddev: 0.0064122539939709235",
            "extra": "mean: 35.56273529999885 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 6.675977830973687,
            "unit": "iter/sec",
            "range": "stddev: 0.017157536679053485",
            "extra": "mean: 149.79079099999808 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 12.535005538503865,
            "unit": "iter/sec",
            "range": "stddev: 0.014629908936917103",
            "extra": "mean: 79.77659020000374 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 2.9851062039428373,
            "unit": "iter/sec",
            "range": "stddev: 0.03665900403362022",
            "extra": "mean: 334.99645630000146 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.7640300821750605,
            "unit": "iter/sec",
            "range": "stddev: 0.041554780236060185",
            "extra": "mean: 128.79908880000812 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.256326998001118,
            "unit": "iter/sec",
            "range": "stddev: 0.016955937012448564",
            "extra": "mean: 121.11923379998188 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5327892163646725,
            "unit": "iter/sec",
            "range": "stddev: 0.014968513239687451",
            "extra": "mean: 1.8769148648000056 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.3430125183156013,
            "unit": "iter/sec",
            "range": "stddev: 0.008701891394728337",
            "extra": "mean: 2.9153454950000195 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.08425295291439047,
            "unit": "iter/sec",
            "range": "stddev: 0.10333544022161711",
            "extra": "mean: 11.86902019940003 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.09980468999446981,
            "unit": "iter/sec",
            "range": "stddev: 0.045709681169045044",
            "extra": "mean: 10.019569221200026 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.10157449500893115,
            "unit": "iter/sec",
            "range": "stddev: 0.07049249739502172",
            "extra": "mean: 9.844991106400016 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.851075267184736,
            "unit": "iter/sec",
            "range": "stddev: 0.058956724406570384",
            "extra": "mean: 350.74486160003744 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.9078160176557226,
            "unit": "iter/sec",
            "range": "stddev: 0.05928368324122036",
            "extra": "mean: 343.9007124000227 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.5357539339477557,
            "unit": "iter/sec",
            "range": "stddev: 0.06634054036207884",
            "extra": "mean: 394.3600309999965 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 35.32326174827343,
            "unit": "iter/sec",
            "range": "stddev: 0.005729514124196459",
            "extra": "mean: 28.309956400016745 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 35.39292202719743,
            "unit": "iter/sec",
            "range": "stddev: 0.0040054741811016426",
            "extra": "mean: 28.254236799989485 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 38.140454512219414,
            "unit": "iter/sec",
            "range": "stddev: 0.008282089638494316",
            "extra": "mean: 26.218879999964884 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 39.35507608934,
            "unit": "iter/sec",
            "range": "stddev: 0.0048266939498470985",
            "extra": "mean: 25.409682800000155 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.857672645985606,
            "unit": "iter/sec",
            "range": "stddev: 0.018283550404234638",
            "extra": "mean: 259.2236542000592 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.129086011729309,
            "unit": "iter/sec",
            "range": "stddev: 0.008979741168036206",
            "extra": "mean: 163.15646380003272 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.8198938653034866,
            "unit": "iter/sec",
            "range": "stddev: 0.005357166470044199",
            "extra": "mean: 261.7873781999833 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.951630499373632,
            "unit": "iter/sec",
            "range": "stddev: 0.004517264550782832",
            "extra": "mean: 143.85114399997292 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.836236560846503,
            "unit": "iter/sec",
            "range": "stddev: 0.016966931442887453",
            "extra": "mean: 260.67214159998 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.578013082834858,
            "unit": "iter/sec",
            "range": "stddev: 0.014378297164592985",
            "extra": "mean: 152.02158880003935 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.72348275785721,
            "unit": "iter/sec",
            "range": "stddev: 0.0014359921929161317",
            "extra": "mean: 37.420272240001395 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6452414721699402,
            "unit": "iter/sec",
            "range": "stddev: 0.007039857835739499",
            "extra": "mean: 1.549807387050015 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.21092337349342,
            "unit": "iter/sec",
            "range": "stddev: 0.013166583270973942",
            "extra": "mean: 452.2997096999916 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 135.3020356809784,
            "unit": "iter/sec",
            "range": "stddev: 0.001815193230636697",
            "extra": "mean: 7.390871800021159 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 95.11799744267644,
            "unit": "iter/sec",
            "range": "stddev: 0.002546457164925373",
            "extra": "mean: 10.513257500008422 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "91d09ab581f182bd0cece5ad97dfaa5e2f113fe2",
          "message": "feat: forward the offset keywords and the experiment sampling rate in the `Dataset` event loaders (#1845)",
          "timestamp": "2026-11-25T18:44:13Z",
          "tree_id": "750c144311d29b90fdca4dc0b91d2a4e7674c963",
          "url": "https://github.com/pymovements/pymovements/commit/91d09ab581f182bd0cece5ad97dfaa5e2f113fe2"
        },
        "date": 1795632877916,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 34.87531869544806,
            "unit": "iter/sec",
            "range": "stddev: 0.004832942861239027",
            "extra": "mean: 28.673573100007843 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 8.117479698929447,
            "unit": "iter/sec",
            "range": "stddev: 0.015292566020753292",
            "extra": "mean: 123.19094560000963 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 16.478113246805826,
            "unit": "iter/sec",
            "range": "stddev: 0.00661031349723077",
            "extra": "mean: 60.68655949999879 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.682420191955805,
            "unit": "iter/sec",
            "range": "stddev: 0.027903637423802984",
            "extra": "mean: 271.56053569999585 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 8.680781692932834,
            "unit": "iter/sec",
            "range": "stddev: 0.03202562666418853",
            "extra": "mean: 115.19699899999978 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.51746440251257,
            "unit": "iter/sec",
            "range": "stddev: 0.015832804282333968",
            "extra": "mean: 105.07000160000644 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6546157443561477,
            "unit": "iter/sec",
            "range": "stddev: 0.011942092794276226",
            "extra": "mean: 1.5276137315999905 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.4283055884217209,
            "unit": "iter/sec",
            "range": "stddev: 0.012307632615805156",
            "extra": "mean: 2.334781583600011 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11652614315677755,
            "unit": "iter/sec",
            "range": "stddev: 0.031036179408831605",
            "extra": "mean: 8.581765198000005 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.13477762891787198,
            "unit": "iter/sec",
            "range": "stddev: 0.04794721470365809",
            "extra": "mean: 7.419628969800021 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.13751072963736413,
            "unit": "iter/sec",
            "range": "stddev: 0.0379499524779957",
            "extra": "mean: 7.272159799000019 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.4538858182437475,
            "unit": "iter/sec",
            "range": "stddev: 0.04667073082269873",
            "extra": "mean: 289.52896900004816 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.3351429440964644,
            "unit": "iter/sec",
            "range": "stddev: 0.0482039706081814",
            "extra": "mean: 299.8372234000044 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.0913104198910237,
            "unit": "iter/sec",
            "range": "stddev: 0.0472794972352848",
            "extra": "mean: 323.4874095999885 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 46.94892239874549,
            "unit": "iter/sec",
            "range": "stddev: 0.00329007829580449",
            "extra": "mean: 21.299743400004445 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 45.71181612682592,
            "unit": "iter/sec",
            "range": "stddev: 0.002333288140315926",
            "extra": "mean: 21.87618180003028 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 41.21553277919262,
            "unit": "iter/sec",
            "range": "stddev: 0.004142549364827773",
            "extra": "mean: 24.262697399967692 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 51.37576066952511,
            "unit": "iter/sec",
            "range": "stddev: 0.002785775126233626",
            "extra": "mean: 19.464431999995213 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.733871272160684,
            "unit": "iter/sec",
            "range": "stddev: 0.017775428315214278",
            "extra": "mean: 211.2435979999873 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 7.98233208496635,
            "unit": "iter/sec",
            "range": "stddev: 0.008639475958872548",
            "extra": "mean: 125.27667220001604 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.507945569622725,
            "unit": "iter/sec",
            "range": "stddev: 0.020557563477322925",
            "extra": "mean: 221.8305399999963 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.418196597387764,
            "unit": "iter/sec",
            "range": "stddev: 0.017145192441099456",
            "extra": "mean: 134.80365299999448 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.8013663044516965,
            "unit": "iter/sec",
            "range": "stddev: 0.019439800578408262",
            "extra": "mean: 208.27404879998994 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 7.451102116283932,
            "unit": "iter/sec",
            "range": "stddev: 0.008236354280624704",
            "extra": "mean: 134.20833379998385 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 37.034232283741254,
            "unit": "iter/sec",
            "range": "stddev: 0.0008456543823843972",
            "extra": "mean: 27.002044820003448 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.9114813870237913,
            "unit": "iter/sec",
            "range": "stddev: 0.009422063869517758",
            "extra": "mean: 1.0971151075999956 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.65532848696033,
            "unit": "iter/sec",
            "range": "stddev: 0.006411527124286495",
            "extra": "mean: 376.6012397000054 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 157.98162673659291,
            "unit": "iter/sec",
            "range": "stddev: 0.0015019996563769113",
            "extra": "mean: 6.329850000008719 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 130.69149365906287,
            "unit": "iter/sec",
            "range": "stddev: 0.0020807039699138104",
            "extra": "mean: 7.651607400009652 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "2f36b2f74c98e61862908042612058d6ed0bd3d3",
          "message": "docs: PMEP 2: metadata sidecars for saved files (#1759)",
          "timestamp": "2026-11-25T19:02:19Z",
          "tree_id": "5c6bff0645756eac59a4ad95aa7c8e9777132c31",
          "url": "https://github.com/pymovements/pymovements/commit/2f36b2f74c98e61862908042612058d6ed0bd3d3"
        },
        "date": 1795634122878,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.4136699495873,
            "unit": "iter/sec",
            "range": "stddev: 0.00563335191297872",
            "extra": "mean: 35.19432730000176 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 6.890459526722942,
            "unit": "iter/sec",
            "range": "stddev: 0.018919420658287507",
            "extra": "mean: 145.12820170000964 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.248357327232993,
            "unit": "iter/sec",
            "range": "stddev: 0.007676459586229723",
            "extra": "mean: 75.48105589999636 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.071901090486225,
            "unit": "iter/sec",
            "range": "stddev: 0.036080842063787436",
            "extra": "mean: 325.5313145000116 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.856670409735914,
            "unit": "iter/sec",
            "range": "stddev: 0.04422072205561245",
            "extra": "mean: 127.28038060000699 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.132814323147514,
            "unit": "iter/sec",
            "range": "stddev: 0.03402953340726803",
            "extra": "mean: 122.95866600001091 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5269646405363471,
            "unit": "iter/sec",
            "range": "stddev: 0.03243612792722598",
            "extra": "mean: 1.8976605317999997 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.3376704951166835,
            "unit": "iter/sec",
            "range": "stddev: 0.013618391929399478",
            "extra": "mean: 2.9614669166 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.09127656455445737,
            "unit": "iter/sec",
            "range": "stddev: 0.02964875181039775",
            "extra": "mean: 10.955714699399982 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.10604700603885793,
            "unit": "iter/sec",
            "range": "stddev: 0.0222520029762273",
            "extra": "mean: 9.429780597799981 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.10805872681431739,
            "unit": "iter/sec",
            "range": "stddev: 0.013257086606696607",
            "extra": "mean: 9.254227117800019 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.834392315683265,
            "unit": "iter/sec",
            "range": "stddev: 0.053837743250723685",
            "extra": "mean: 352.8093110000327 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.8897032039126866,
            "unit": "iter/sec",
            "range": "stddev: 0.07384470170158687",
            "extra": "mean: 346.0563003999823 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.584811160471458,
            "unit": "iter/sec",
            "range": "stddev: 0.06572590105776649",
            "extra": "mean: 386.87545739999223 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 38.036255093327,
            "unit": "iter/sec",
            "range": "stddev: 0.0034752007194329506",
            "extra": "mean: 26.290706000008868 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 34.87017151688866,
            "unit": "iter/sec",
            "range": "stddev: 0.0036925145743273717",
            "extra": "mean: 28.677805600000283 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 34.23064683777785,
            "unit": "iter/sec",
            "range": "stddev: 0.00734245973835294",
            "extra": "mean: 29.21358759999748 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 36.231130555463615,
            "unit": "iter/sec",
            "range": "stddev: 0.0037524278729341933",
            "extra": "mean: 27.600574000007327 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.7384386448384186,
            "unit": "iter/sec",
            "range": "stddev: 0.014258685635418055",
            "extra": "mean: 267.49135000000024 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.10767659897401,
            "unit": "iter/sec",
            "range": "stddev: 0.013199317759994895",
            "extra": "mean: 163.72838079998928 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.8300574991980545,
            "unit": "iter/sec",
            "range": "stddev: 0.024574535012642607",
            "extra": "mean: 261.0926859999836 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.509444420115648,
            "unit": "iter/sec",
            "range": "stddev: 0.0073592362909021694",
            "extra": "mean: 153.62294160001966 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.8774962418320498,
            "unit": "iter/sec",
            "range": "stddev: 0.009596833057177241",
            "extra": "mean: 257.89838019998115 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.3180617306686955,
            "unit": "iter/sec",
            "range": "stddev: 0.01397212294274462",
            "extra": "mean: 158.2763895999733 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 28.703322651673364,
            "unit": "iter/sec",
            "range": "stddev: 0.00032724838992779923",
            "extra": "mean: 34.83917218000897 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.71210864827451,
            "unit": "iter/sec",
            "range": "stddev: 0.0065267002213822345",
            "extra": "mean: 1.4042800946499825 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.268561019169057,
            "unit": "iter/sec",
            "range": "stddev: 0.0073281137041352785",
            "extra": "mean: 440.8080679999898 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 137.46882636600333,
            "unit": "iter/sec",
            "range": "stddev: 0.0016581425787418798",
            "extra": "mean: 7.274376500004109 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 101.33199180627992,
            "unit": "iter/sec",
            "range": "stddev: 0.002780969804115965",
            "extra": "mean: 9.868551699958061 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "66853113+pre-commit-ci[bot]@users.noreply.github.com",
            "name": "pre-commit-ci[bot]",
            "username": "pre-commit-ci[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "9b776dab3733f7d882b85cb8afa5d8cba0edab32",
          "message": "ci: pre-commit autoupdate (#1875)\n\nupdates:\n- [github.com/PyCQA/pylint: v4.1.4 → v4.1.5](https://github.com/PyCQA/pylint/compare/v4.1.4...v4.1.5)",
          "timestamp": "2026-12-02T11:22:31+01:00",
          "tree_id": "532d5d870ae384b98c54f5ddad43e4e0f4e2ec0e",
          "url": "https://github.com/pymovements/pymovements/commit/9b776dab3733f7d882b85cb8afa5d8cba0edab32"
        },
        "date": 1796207478624,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 35.80258819487252,
            "unit": "iter/sec",
            "range": "stddev: 0.00451108315863058",
            "extra": "mean: 27.930941600004644 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 8.920796213926513,
            "unit": "iter/sec",
            "range": "stddev: 0.024263026357949902",
            "extra": "mean: 112.09761729999741 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 16.172151020964495,
            "unit": "iter/sec",
            "range": "stddev: 0.006113825815865308",
            "extra": "mean: 61.83469340001011 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.774083890821298,
            "unit": "iter/sec",
            "range": "stddev: 0.035276313533206975",
            "extra": "mean: 264.96496340000135 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.240163964196084,
            "unit": "iter/sec",
            "range": "stddev: 0.026829841326900333",
            "extra": "mean: 108.2231878000016 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.044374727387176,
            "unit": "iter/sec",
            "range": "stddev: 0.013648467128302765",
            "extra": "mean: 124.31046960001595 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.7515229742334746,
            "unit": "iter/sec",
            "range": "stddev: 0.018840050485405886",
            "extra": "mean: 1.3306313104000083 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.4934891421693314,
            "unit": "iter/sec",
            "range": "stddev: 0.03254463562201006",
            "extra": "mean: 2.0263870358000076 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.15349808661496003,
            "unit": "iter/sec",
            "range": "stddev: 0.07620873571296229",
            "extra": "mean: 6.514739186999998 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.18167784427848996,
            "unit": "iter/sec",
            "range": "stddev: 0.058258543471504526",
            "extra": "mean: 5.504248489800011 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.18081386478371844,
            "unit": "iter/sec",
            "range": "stddev: 0.06293684417776514",
            "extra": "mean: 5.530549336999991 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.876919676065176,
            "unit": "iter/sec",
            "range": "stddev: 0.05080752043958639",
            "extra": "mean: 257.93673420000687 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.925402696032373,
            "unit": "iter/sec",
            "range": "stddev: 0.04717068428054054",
            "extra": "mean: 254.75093319998905 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.549274204658683,
            "unit": "iter/sec",
            "range": "stddev: 0.052234444493535204",
            "extra": "mean: 281.74774400000615 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 47.95748266073271,
            "unit": "iter/sec",
            "range": "stddev: 0.0038269923274512198",
            "extra": "mean: 20.85180339998942 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 55.856568464844585,
            "unit": "iter/sec",
            "range": "stddev: 0.0034684750509876012",
            "extra": "mean: 17.902997400017284 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 45.23938038114959,
            "unit": "iter/sec",
            "range": "stddev: 0.0024725387938033137",
            "extra": "mean: 22.1046352000144 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 57.62009043845606,
            "unit": "iter/sec",
            "range": "stddev: 0.0032897959877105057",
            "extra": "mean: 17.355057799989027 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 5.4277632541626115,
            "unit": "iter/sec",
            "range": "stddev: 0.006450880960543458",
            "extra": "mean: 184.23795460000747 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 8.505627187707418,
            "unit": "iter/sec",
            "range": "stddev: 0.004769203965295535",
            "extra": "mean: 117.56922540000687 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 5.136619912604621,
            "unit": "iter/sec",
            "range": "stddev: 0.013206335608524994",
            "extra": "mean: 194.68055199998844 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.843980590477717,
            "unit": "iter/sec",
            "range": "stddev: 0.008968769850936989",
            "extra": "mean: 127.48629200000322 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 5.153623959154628,
            "unit": "iter/sec",
            "range": "stddev: 0.013480735245513796",
            "extra": "mean: 194.03821620001054 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 7.951492144811791,
            "unit": "iter/sec",
            "range": "stddev: 0.012285577176383431",
            "extra": "mean: 125.76255900000888 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 44.103457407007475,
            "unit": "iter/sec",
            "range": "stddev: 0.0009162887076713868",
            "extra": "mean: 22.673959340002057 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.1177736584434008,
            "unit": "iter/sec",
            "range": "stddev: 0.0048361021508442886",
            "extra": "mean: 894.6355037500069 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.526883525195694,
            "unit": "iter/sec",
            "range": "stddev: 0.015014140755051145",
            "extra": "mean: 395.7443981999745 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 197.4960775801138,
            "unit": "iter/sec",
            "range": "stddev: 0.001409975275001299",
            "extra": "mean: 5.063391699991371 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 146.44612739022304,
            "unit": "iter/sec",
            "range": "stddev: 0.0021337229572227626",
            "extra": "mean: 6.82844960000466 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49326130+cbueth@users.noreply.github.com",
            "name": "Carlson Büth",
            "username": "cbueth"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "537ca21b1c7694d1078fb4b34801d9290d3c2820",
          "message": "test: add fixation correction benchmark (#1862)",
          "timestamp": "2026-12-02T16:42:36+01:00",
          "tree_id": "48799c90b42f7437550836f9c8b98dc724898e65",
          "url": "https://github.com/pymovements/pymovements/commit/537ca21b1c7694d1078fb4b34801d9290d3c2820"
        },
        "date": 1796227022826,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 29.252966782503695,
            "unit": "iter/sec",
            "range": "stddev: 0.005684635249481913",
            "extra": "mean: 34.184566900000846 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 6.949630678730137,
            "unit": "iter/sec",
            "range": "stddev: 0.018576644224415056",
            "extra": "mean: 143.89253850000614 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.633918424080038,
            "unit": "iter/sec",
            "range": "stddev: 0.008458964066188799",
            "extra": "mean: 73.34648550000225 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.167638695562404,
            "unit": "iter/sec",
            "range": "stddev: 0.04002240533546523",
            "extra": "mean: 315.6925697999952 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 8.603187360473601,
            "unit": "iter/sec",
            "range": "stddev: 0.04326620558322425",
            "extra": "mean: 116.23598999998421 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 7.254552703004414,
            "unit": "iter/sec",
            "range": "stddev: 0.01853419008033362",
            "extra": "mean: 137.84447379999847 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 336.7765820127753,
            "unit": "iter/sec",
            "range": "stddev: 0.0001450797436754334",
            "extra": "mean: 2.969327599987537 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 321.68463929533175,
            "unit": "iter/sec",
            "range": "stddev: 0.00018554756487515513",
            "extra": "mean: 3.1086345999938203 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 274.6448279345816,
            "unit": "iter/sec",
            "range": "stddev: 0.00005653466174706193",
            "extra": "mean: 3.6410662000093907 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 233.70828868006353,
            "unit": "iter/sec",
            "range": "stddev: 0.00003547363936574334",
            "extra": "mean: 4.278838399989127 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 365.603630239085,
            "unit": "iter/sec",
            "range": "stddev: 0.000018172470662252565",
            "extra": "mean: 2.735202600001685 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 348.06364190571543,
            "unit": "iter/sec",
            "range": "stddev: 0.00010820754634531712",
            "extra": "mean: 2.8730377999977463 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 129.92073821604495,
            "unit": "iter/sec",
            "range": "stddev: 0.0016281726842541397",
            "extra": "mean: 7.6970005999896784 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 158.27842707453863,
            "unit": "iter/sec",
            "range": "stddev: 0.00008386300897571165",
            "extra": "mean: 6.317980400001488 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 90.38870015433115,
            "unit": "iter/sec",
            "range": "stddev: 0.00019906451720274124",
            "extra": "mean: 11.063329799992516 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 87.97300931776815,
            "unit": "iter/sec",
            "range": "stddev: 0.00025170603351376916",
            "extra": "mean: 11.367122799993012 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 7.390742782479452,
            "unit": "iter/sec",
            "range": "stddev: 0.00037076929809968726",
            "extra": "mean: 135.30439760000945 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 25.404497651900865,
            "unit": "iter/sec",
            "range": "stddev: 0.00009563116428576089",
            "extra": "mean: 39.36310859999139 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 57.10720723449451,
            "unit": "iter/sec",
            "range": "stddev: 0.002220129655367331",
            "extra": "mean: 17.510924600003364 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 42.98890175297368,
            "unit": "iter/sec",
            "range": "stddev: 0.00008967484693285994",
            "extra": "mean: 23.261817800005247 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 16.068707324365775,
            "unit": "iter/sec",
            "range": "stddev: 0.0005193897468326718",
            "extra": "mean: 62.2327595999991 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 8.443717588970719,
            "unit": "iter/sec",
            "range": "stddev: 0.0011582617289303096",
            "extra": "mean: 118.43124659998239 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 17.137012070367387,
            "unit": "iter/sec",
            "range": "stddev: 0.0029838294589503663",
            "extra": "mean: 58.35322959999303 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 11.005957648142086,
            "unit": "iter/sec",
            "range": "stddev: 0.0023218602347403953",
            "extra": "mean: 90.85988079999652 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 119.27966343295299,
            "unit": "iter/sec",
            "range": "stddev: 0.00010940928536363032",
            "extra": "mean: 8.38365879999401 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 117.15480740186092,
            "unit": "iter/sec",
            "range": "stddev: 0.00013935716103353053",
            "extra": "mean: 8.535714599997846 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 2.5661404230663605,
            "unit": "iter/sec",
            "range": "stddev: 0.002179602771086901",
            "extra": "mean: 389.6902878000219 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 2.5740744599182674,
            "unit": "iter/sec",
            "range": "stddev: 0.008059416390419348",
            "extra": "mean: 388.4891504000052 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.3727990374109352,
            "unit": "iter/sec",
            "range": "stddev: 0.011372716866995841",
            "extra": "mean: 2.6824103595999986 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.1742105178690361,
            "unit": "iter/sec",
            "range": "stddev: 0.026163483505751668",
            "extra": "mean: 5.740181547200018 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5187666804666349,
            "unit": "iter/sec",
            "range": "stddev: 0.011926526750248726",
            "extra": "mean: 1.9276488596000263 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.33877522276754485,
            "unit": "iter/sec",
            "range": "stddev: 0.020444121043237957",
            "extra": "mean: 2.9518097334000233 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.08567423595763778,
            "unit": "iter/sec",
            "range": "stddev: 0.05811294421049096",
            "extra": "mean: 11.672120431800021 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.10139361468656015,
            "unit": "iter/sec",
            "range": "stddev: 0.0369211537419171",
            "extra": "mean: 9.86255399900001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.10316619668132447,
            "unit": "iter/sec",
            "range": "stddev: 0.0642545442859768",
            "extra": "mean: 9.69309746959998 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.983959660985861,
            "unit": "iter/sec",
            "range": "stddev: 0.055844136401007965",
            "extra": "mean: 335.1251737999746 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.0199536217866942,
            "unit": "iter/sec",
            "range": "stddev: 0.0663349860576748",
            "extra": "mean: 331.13091300003816 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.70401675545511,
            "unit": "iter/sec",
            "range": "stddev: 0.07429300977218899",
            "extra": "mean: 369.8201935999805 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 35.61252876392956,
            "unit": "iter/sec",
            "range": "stddev: 0.00353879363196918",
            "extra": "mean: 28.08000540003377 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 35.9815082968669,
            "unit": "iter/sec",
            "range": "stddev: 0.004218945775440985",
            "extra": "mean: 27.792053400025907 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 33.49990850171427,
            "unit": "iter/sec",
            "range": "stddev: 0.006104323825289307",
            "extra": "mean: 29.8508277999872 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 35.23543911684134,
            "unit": "iter/sec",
            "range": "stddev: 0.003397806169654916",
            "extra": "mean: 28.38051760002145 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.536269767490528,
            "unit": "iter/sec",
            "range": "stddev: 0.03131638571569776",
            "extra": "mean: 282.7838558000167 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.0406411047429645,
            "unit": "iter/sec",
            "range": "stddev: 0.010207525512994146",
            "extra": "mean: 165.54534239996883 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.9325265401730474,
            "unit": "iter/sec",
            "range": "stddev: 0.01560691568295143",
            "extra": "mean: 254.28944720001712 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.8078334749796054,
            "unit": "iter/sec",
            "range": "stddev: 0.007329928545357684",
            "extra": "mean: 146.88960940000015 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.8359904808489786,
            "unit": "iter/sec",
            "range": "stddev: 0.01905766822161477",
            "extra": "mean: 260.68886379996457 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.546526514176906,
            "unit": "iter/sec",
            "range": "stddev: 0.007391602384366335",
            "extra": "mean: 152.75276099996518 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.96365032241128,
            "unit": "iter/sec",
            "range": "stddev: 0.0006592352757733844",
            "extra": "mean: 37.08696664000399 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6338928602952177,
            "unit": "iter/sec",
            "range": "stddev: 0.006423793318520839",
            "extra": "mean: 1.5775536571500084 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.374205651064261,
            "unit": "iter/sec",
            "range": "stddev: 0.0031371668883562465",
            "extra": "mean: 421.19350510000686 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 144.9608162940204,
            "unit": "iter/sec",
            "range": "stddev: 0.0020094052699911043",
            "extra": "mean: 6.898415900002419 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 102.9784530048706,
            "unit": "iter/sec",
            "range": "stddev: 0.0026585711767710433",
            "extra": "mean: 9.710769299988442 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "chenyangsu87@gmail.com",
            "name": "Chen-Yang Su",
            "username": "chenyangsu"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "21c389d4235db068854337ecebc48d8f23e8e1ac",
          "message": "fix: restore null values in resample when fill_null_strategy is None (#1870)",
          "timestamp": "2026-12-02T17:42:08+01:00",
          "tree_id": "ab00857ebfd9f0db2346e19b43c762d7e7dec0b2",
          "url": "https://github.com/pymovements/pymovements/commit/21c389d4235db068854337ecebc48d8f23e8e1ac"
        },
        "date": 1796230449266,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 34.602838344880986,
            "unit": "iter/sec",
            "range": "stddev: 0.004288512764113006",
            "extra": "mean: 28.89936339999508 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.562617516364173,
            "unit": "iter/sec",
            "range": "stddev: 0.016850433527667717",
            "extra": "mean: 132.22935020000364 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 15.745378734489003,
            "unit": "iter/sec",
            "range": "stddev: 0.0067503700929380985",
            "extra": "mean: 63.51069840000605 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.4414672608666117,
            "unit": "iter/sec",
            "range": "stddev: 0.02893642741931469",
            "extra": "mean: 290.5737362000025 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.1941380985222,
            "unit": "iter/sec",
            "range": "stddev: 0.0294811327586111",
            "extra": "mean: 108.76495319998867 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.701233423160268,
            "unit": "iter/sec",
            "range": "stddev: 0.016350324868900337",
            "extra": "mean: 103.07967620000227 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 445.22201975566475,
            "unit": "iter/sec",
            "range": "stddev: 0.00005950338128681571",
            "extra": "mean: 2.2460703999968246 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 432.3129738462287,
            "unit": "iter/sec",
            "range": "stddev: 0.00004883916370143862",
            "extra": "mean: 2.313138999977582 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 374.24841561752146,
            "unit": "iter/sec",
            "range": "stddev: 0.00002751052240125642",
            "extra": "mean: 2.67202200001293 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 307.6443151795514,
            "unit": "iter/sec",
            "range": "stddev: 0.00005359502232005946",
            "extra": "mean: 3.2505069999956504 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 481.5304192432192,
            "unit": "iter/sec",
            "range": "stddev: 0.00005265750936436425",
            "extra": "mean: 2.076711999984582 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 485.6724207521343,
            "unit": "iter/sec",
            "range": "stddev: 0.000022442853774371493",
            "extra": "mean: 2.0590009999978065 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 185.91738983851903,
            "unit": "iter/sec",
            "range": "stddev: 0.000073629266879524",
            "extra": "mean: 5.378733000009106 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 166.3370420948588,
            "unit": "iter/sec",
            "range": "stddev: 0.0012516550567318878",
            "extra": "mean: 6.01189000000204 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 105.59469857162908,
            "unit": "iter/sec",
            "range": "stddev: 0.0013066295319157288",
            "extra": "mean: 9.47017240000605 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 106.80931378071439,
            "unit": "iter/sec",
            "range": "stddev: 0.0012517269853480686",
            "extra": "mean: 9.362479399999302 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 9.439413864051922,
            "unit": "iter/sec",
            "range": "stddev: 0.007694238459458452",
            "extra": "mean: 105.93878119999545 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 7.419761926581044,
            "unit": "iter/sec",
            "range": "stddev: 0.0011844966416127898",
            "extra": "mean: 134.7752137999919 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 92.11015202550406,
            "unit": "iter/sec",
            "range": "stddev: 0.001485008870561347",
            "extra": "mean: 10.856566599989037 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 56.45643018474333,
            "unit": "iter/sec",
            "range": "stddev: 0.00013107616232559328",
            "extra": "mean: 17.71277419999251 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 11.88629679739423,
            "unit": "iter/sec",
            "range": "stddev: 0.0004989568540465867",
            "extra": "mean: 84.13049219999493 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 14.030869439325784,
            "unit": "iter/sec",
            "range": "stddev: 0.0028676418285670416",
            "extra": "mean: 71.27142079999658 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 26.356364403102518,
            "unit": "iter/sec",
            "range": "stddev: 0.0035909704759405064",
            "extra": "mean: 37.94149999998808 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 18.534767056379604,
            "unit": "iter/sec",
            "range": "stddev: 0.0016617703157026029",
            "extra": "mean: 53.95266080000738 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 160.42560785446696,
            "unit": "iter/sec",
            "range": "stddev: 0.00028885184500774473",
            "extra": "mean: 6.233418799990886 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 151.8504049989824,
            "unit": "iter/sec",
            "range": "stddev: 0.00011961646685296272",
            "extra": "mean: 6.585428599987608 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 4.917999436399209,
            "unit": "iter/sec",
            "range": "stddev: 0.0008743988258508205",
            "extra": "mean: 203.33471220000092 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 5.036493282000789,
            "unit": "iter/sec",
            "range": "stddev: 0.0009693593317227045",
            "extra": "mean: 198.55084560000478 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.5383057222014836,
            "unit": "iter/sec",
            "range": "stddev: 0.008526154797274258",
            "extra": "mean: 1.8576804198000105 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.25646622600801533,
            "unit": "iter/sec",
            "range": "stddev: 0.041066059453155154",
            "extra": "mean: 3.8991488881999885 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6535781292630937,
            "unit": "iter/sec",
            "range": "stddev: 0.018565033718678483",
            "extra": "mean: 1.5300389581999867 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.41246398216330127,
            "unit": "iter/sec",
            "range": "stddev: 0.017704145740117555",
            "extra": "mean: 2.4244541177999963 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11725898654081511,
            "unit": "iter/sec",
            "range": "stddev: 0.040375735236111134",
            "extra": "mean: 8.5281310158 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.1369830862567342,
            "unit": "iter/sec",
            "range": "stddev: 0.03811203390554389",
            "extra": "mean: 7.300171337399979 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.13974785948348237,
            "unit": "iter/sec",
            "range": "stddev: 0.037319691874665",
            "extra": "mean: 7.155744665400016 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.21166900375298,
            "unit": "iter/sec",
            "range": "stddev: 0.0434168652224248",
            "extra": "mean: 311.36458920002497 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.368857100472978,
            "unit": "iter/sec",
            "range": "stddev: 0.04373045017147338",
            "extra": "mean: 296.8365740000081 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.050401869398675,
            "unit": "iter/sec",
            "range": "stddev: 0.05500745922130879",
            "extra": "mean: 327.8256579999834 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 40.532844120333586,
            "unit": "iter/sec",
            "range": "stddev: 0.005636791376091801",
            "extra": "mean: 24.671350399967196 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 44.06043911432357,
            "unit": "iter/sec",
            "range": "stddev: 0.0037594934184240762",
            "extra": "mean: 22.696096999970905 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 41.822281451093865,
            "unit": "iter/sec",
            "range": "stddev: 0.0058786724641046095",
            "extra": "mean: 23.91069940001671 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 47.001426051483556,
            "unit": "iter/sec",
            "range": "stddev: 0.004092224932178291",
            "extra": "mean: 21.27595019999262 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.729306879206278,
            "unit": "iter/sec",
            "range": "stddev: 0.01842905111645899",
            "extra": "mean: 211.4474753999957 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 7.764280638731032,
            "unit": "iter/sec",
            "range": "stddev: 0.01434756736536813",
            "extra": "mean: 128.79493240000102 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.943481844386243,
            "unit": "iter/sec",
            "range": "stddev: 0.00705469363364378",
            "extra": "mean: 202.28657280001698 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.699643936742506,
            "unit": "iter/sec",
            "range": "stddev: 0.009039648797310647",
            "extra": "mean: 129.87613559998863 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.73623517467292,
            "unit": "iter/sec",
            "range": "stddev: 0.005537212560188348",
            "extra": "mean: 211.13816420001967 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 7.39683459120889,
            "unit": "iter/sec",
            "range": "stddev: 0.01048657909436191",
            "extra": "mean: 135.19296499998745 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 37.26972721079399,
            "unit": "iter/sec",
            "range": "stddev: 0.0002993385657085583",
            "extra": "mean: 26.831427940003323 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.910726526533373,
            "unit": "iter/sec",
            "range": "stddev: 0.016028800989282888",
            "extra": "mean: 1.0980244572500168 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.7786741981421352,
            "unit": "iter/sec",
            "range": "stddev: 0.009732266902634042",
            "extra": "mean: 359.8838614000215 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 168.3677052357625,
            "unit": "iter/sec",
            "range": "stddev: 0.0013884189593467483",
            "extra": "mean: 5.939381299992874 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 124.3103463985077,
            "unit": "iter/sec",
            "range": "stddev: 0.0022791570490561033",
            "extra": "mean: 8.044382700006736 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "101206178+itzzdev09@users.noreply.github.com",
            "name": "Devraj Pal",
            "username": "itzzdev09"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": false,
          "id": "1e96555083c3b995816bde56ef09a5c1e6c086bc",
          "message": "feat: allow parsing a subset of event types in from_asc() (#1846)",
          "timestamp": "2026-12-02T18:14:24+01:00",
          "tree_id": "72c8ca64d6825921ea7ef00e585ce9222a56c337",
          "url": "https://github.com/pymovements/pymovements/commit/1e96555083c3b995816bde56ef09a5c1e6c086bc"
        },
        "date": 1796233607151,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.94794397473656,
            "unit": "iter/sec",
            "range": "stddev: 0.006207366843870305",
            "extra": "mean: 34.54476770000383 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.2024013912537175,
            "unit": "iter/sec",
            "range": "stddev: 0.016999205051213034",
            "extra": "mean: 138.84258119998094 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.325511418035447,
            "unit": "iter/sec",
            "range": "stddev: 0.006220735628778289",
            "extra": "mean: 75.04402410000921 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.1187820666504678,
            "unit": "iter/sec",
            "range": "stddev: 0.039035266392211145",
            "extra": "mean: 320.6379858000105 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 8.045025795385216,
            "unit": "iter/sec",
            "range": "stddev: 0.040911540221677735",
            "extra": "mean: 124.30040940000708 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.091991468038636,
            "unit": "iter/sec",
            "range": "stddev: 0.01320502126074857",
            "extra": "mean: 123.57897359997878 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 337.6808162553149,
            "unit": "iter/sec",
            "range": "stddev: 0.00008796004358113449",
            "extra": "mean: 2.9613764000259835 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 316.3999257069148,
            "unit": "iter/sec",
            "range": "stddev: 0.0000869564515916029",
            "extra": "mean: 3.1605570000238004 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 253.87032933195295,
            "unit": "iter/sec",
            "range": "stddev: 0.0003127937323265256",
            "extra": "mean: 3.9390187999970294 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 231.94656656200476,
            "unit": "iter/sec",
            "range": "stddev: 0.00008544000830529984",
            "extra": "mean: 4.311337800004367 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 354.38179265586757,
            "unit": "iter/sec",
            "range": "stddev: 0.00006046439417178923",
            "extra": "mean: 2.8218154000114737 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 361.1591793896019,
            "unit": "iter/sec",
            "range": "stddev: 0.00003641845664335465",
            "extra": "mean: 2.768862200014155 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 125.48646711228083,
            "unit": "iter/sec",
            "range": "stddev: 0.0017133367067091797",
            "extra": "mean: 7.968986800028688 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 155.77638138443317,
            "unit": "iter/sec",
            "range": "stddev: 0.00008231854760443725",
            "extra": "mean: 6.419458400000622 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 82.73588235862444,
            "unit": "iter/sec",
            "range": "stddev: 0.0018759949010630054",
            "extra": "mean: 12.086654199993063 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 86.82011902750214,
            "unit": "iter/sec",
            "range": "stddev: 0.00007319753669712635",
            "extra": "mean: 11.518067600013637 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 7.200995885060289,
            "unit": "iter/sec",
            "range": "stddev: 0.0052632896102883945",
            "extra": "mean: 138.8696807999395 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 24.968203367521415,
            "unit": "iter/sec",
            "range": "stddev: 0.00011229059498181856",
            "extra": "mean: 40.05093940002098 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 56.15187221688321,
            "unit": "iter/sec",
            "range": "stddev: 0.0024631983933061",
            "extra": "mean: 17.808845199988355 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 41.64012247658352,
            "unit": "iter/sec",
            "range": "stddev: 0.0009098476297575986",
            "extra": "mean: 24.015299200004847 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 16.15745896167098,
            "unit": "iter/sec",
            "range": "stddev: 0.00031900130304690394",
            "extra": "mean: 61.890919999996186 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 8.494432843003018,
            "unit": "iter/sec",
            "range": "stddev: 0.0008195780621078052",
            "extra": "mean: 117.72416339999836 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 16.712250052888294,
            "unit": "iter/sec",
            "range": "stddev: 0.0017361063076661353",
            "extra": "mean: 59.836347399982515 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 10.64511455071524,
            "unit": "iter/sec",
            "range": "stddev: 0.002014125183591326",
            "extra": "mean: 93.93980639999882 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 109.0687241158325,
            "unit": "iter/sec",
            "range": "stddev: 0.0005082960654794302",
            "extra": "mean: 9.168531199998142 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 105.31912780530136,
            "unit": "iter/sec",
            "range": "stddev: 0.0009182916077764394",
            "extra": "mean: 9.49495139998362 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 2.56578784329492,
            "unit": "iter/sec",
            "range": "stddev: 0.0024222992498348778",
            "extra": "mean: 389.74383739998757 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 2.5934813425320034,
            "unit": "iter/sec",
            "range": "stddev: 0.004644429099920297",
            "extra": "mean: 385.58210680000684 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.36655195056089274,
            "unit": "iter/sec",
            "range": "stddev: 0.03557504449225993",
            "extra": "mean: 2.728126254599965 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.17274781709121165,
            "unit": "iter/sec",
            "range": "stddev: 0.01609603961423851",
            "extra": "mean: 5.788785159999998 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5172939994370395,
            "unit": "iter/sec",
            "range": "stddev: 0.005831932487100053",
            "extra": "mean: 1.933136671000011 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.33081550157921,
            "unit": "iter/sec",
            "range": "stddev: 0.013827305143072677",
            "extra": "mean: 3.022832954399996 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.08509582560965852,
            "unit": "iter/sec",
            "range": "stddev: 0.07008533461741794",
            "extra": "mean: 11.751457757600019 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.10034404141468344,
            "unit": "iter/sec",
            "range": "stddev: 0.08569859782467322",
            "extra": "mean: 9.965713817200003 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.10234883516266262,
            "unit": "iter/sec",
            "range": "stddev: 0.11134351876953316",
            "extra": "mean: 9.770506898400004 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.809104199289581,
            "unit": "iter/sec",
            "range": "stddev: 0.057524397459316264",
            "extra": "mean: 355.9853708000219 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.067847197419828,
            "unit": "iter/sec",
            "range": "stddev: 0.06959050686855049",
            "extra": "mean: 325.96147580004526 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.425557988093855,
            "unit": "iter/sec",
            "range": "stddev: 0.07469693493426201",
            "extra": "mean: 412.2762699999839 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 38.32416960277173,
            "unit": "iter/sec",
            "range": "stddev: 0.003449979943498422",
            "extra": "mean: 26.093194200029757 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 38.34726567468711,
            "unit": "iter/sec",
            "range": "stddev: 0.005231333370501354",
            "extra": "mean: 26.07747859999563 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 32.2465585279126,
            "unit": "iter/sec",
            "range": "stddev: 0.003981567867492795",
            "extra": "mean: 31.011061200047152 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 38.81961507012673,
            "unit": "iter/sec",
            "range": "stddev: 0.004776723708825527",
            "extra": "mean: 25.760173000003306 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.975660974887085,
            "unit": "iter/sec",
            "range": "stddev: 0.015796391204754425",
            "extra": "mean: 251.53050179999354 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.326308358445636,
            "unit": "iter/sec",
            "range": "stddev: 0.009365929421086298",
            "extra": "mean: 158.07006919999367 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.9536758647808785,
            "unit": "iter/sec",
            "range": "stddev: 0.026125151682797686",
            "extra": "mean: 252.92918140000893 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.057055745251376,
            "unit": "iter/sec",
            "range": "stddev: 0.0026903323223236328",
            "extra": "mean: 141.70215399997232 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.021798288289995,
            "unit": "iter/sec",
            "range": "stddev: 0.015912622244878473",
            "extra": "mean: 248.64499119998982 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.9216098899895195,
            "unit": "iter/sec",
            "range": "stddev: 0.010217741031708263",
            "extra": "mean: 144.47505940001975 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.60200050916948,
            "unit": "iter/sec",
            "range": "stddev: 0.0009387624605655504",
            "extra": "mean: 37.59115784000187 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6304261646035335,
            "unit": "iter/sec",
            "range": "stddev: 0.009093016060522352",
            "extra": "mean: 1.5862285802000087 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.267849635335315,
            "unit": "iter/sec",
            "range": "stddev: 0.0036999137733583513",
            "extra": "mean: 440.9463415999994 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 141.62220732533356,
            "unit": "iter/sec",
            "range": "stddev: 0.0018355821800776846",
            "extra": "mean: 7.061039499990329 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 102.20466500518268,
            "unit": "iter/sec",
            "range": "stddev: 0.002443109454187788",
            "extra": "mean: 9.784289200001695 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "ddd8ea57e37a17215bf476540405493886013c4e",
          "message": "build: split the datasets extra into excel and rdata (#1836)",
          "timestamp": "2026-12-02T19:47:50+01:00",
          "tree_id": "09082539d44afa16f88e4af55642f496af7c0c68",
          "url": "https://github.com/pymovements/pymovements/commit/ddd8ea57e37a17215bf476540405493886013c4e"
        },
        "date": 1796238855601,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 40.84096179876482,
            "unit": "iter/sec",
            "range": "stddev: 0.005760568428657515",
            "extra": "mean: 24.48522160000266 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 11.250725210496672,
            "unit": "iter/sec",
            "range": "stddev: 0.017554152755218697",
            "extra": "mean: 88.88315919999741 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 20.241364261794473,
            "unit": "iter/sec",
            "range": "stddev: 0.004034722829006026",
            "extra": "mean: 49.403784600008294 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 4.507384782260533,
            "unit": "iter/sec",
            "range": "stddev: 0.022223659176863184",
            "extra": "mean: 221.85813910000434 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.750194099065618,
            "unit": "iter/sec",
            "range": "stddev: 0.027509928948214434",
            "extra": "mean: 102.56206079998265 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 10.553177135603468,
            "unit": "iter/sec",
            "range": "stddev: 0.0037189025264433304",
            "extra": "mean: 94.75819340000271 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 666.2677055678321,
            "unit": "iter/sec",
            "range": "stddev: 0.00009681001142439724",
            "extra": "mean: 1.5008981999926618 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 663.6140420763963,
            "unit": "iter/sec",
            "range": "stddev: 0.000035401575429484154",
            "extra": "mean: 1.5068999999925836 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 534.7772032582276,
            "unit": "iter/sec",
            "range": "stddev: 0.000023331511166997823",
            "extra": "mean: 1.8699376000085977 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 444.7131697913118,
            "unit": "iter/sec",
            "range": "stddev: 0.00007838660133671949",
            "extra": "mean: 2.248640399989199 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 658.6788246453641,
            "unit": "iter/sec",
            "range": "stddev: 0.00010093230085824824",
            "extra": "mean: 1.5181906000066192 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 641.8929371398573,
            "unit": "iter/sec",
            "range": "stddev: 0.0003628064361955864",
            "extra": "mean: 1.5578921999917839 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 278.41474430941486,
            "unit": "iter/sec",
            "range": "stddev: 0.0005090682892675835",
            "extra": "mean: 3.5917638000114493 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 308.65298774240813,
            "unit": "iter/sec",
            "range": "stddev: 0.00007579410170399493",
            "extra": "mean: 3.239884399999937 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 170.99614660143502,
            "unit": "iter/sec",
            "range": "stddev: 0.000046637009420888556",
            "extra": "mean: 5.848085000013725 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 138.67738276725652,
            "unit": "iter/sec",
            "range": "stddev: 0.001304022531907837",
            "extra": "mean: 7.210981200000788 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 13.571992588541397,
            "unit": "iter/sec",
            "range": "stddev: 0.004341607946877279",
            "extra": "mean: 73.68114839999862 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 10.588250523760447,
            "unit": "iter/sec",
            "range": "stddev: 0.003551176366660878",
            "extra": "mean: 94.44430859998647 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 108.96379074385928,
            "unit": "iter/sec",
            "range": "stddev: 0.0012133910224005238",
            "extra": "mean: 9.177360600006068 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 78.83247465335675,
            "unit": "iter/sec",
            "range": "stddev: 0.0005023631089467838",
            "extra": "mean: 12.68512759997975 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 17.603777100213588,
            "unit": "iter/sec",
            "range": "stddev: 0.0017876671181511386",
            "extra": "mean: 56.80599080000093 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 21.0539883422823,
            "unit": "iter/sec",
            "range": "stddev: 0.0016186623330495598",
            "extra": "mean: 47.496938999995564 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 48.155154830212275,
            "unit": "iter/sec",
            "range": "stddev: 0.0021116303969884675",
            "extra": "mean: 20.766208799989272 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 28.52017407026225,
            "unit": "iter/sec",
            "range": "stddev: 0.005146871866436684",
            "extra": "mean: 35.06289959999549 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 238.77401577128546,
            "unit": "iter/sec",
            "range": "stddev: 0.0001007569646924305",
            "extra": "mean: 4.1880603999970845 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 232.27102014373634,
            "unit": "iter/sec",
            "range": "stddev: 0.00021745005031398158",
            "extra": "mean: 4.305315400006293 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 8.710337454447503,
            "unit": "iter/sec",
            "range": "stddev: 0.0032939266782998126",
            "extra": "mean: 114.80611460000318 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 9.119550964108408,
            "unit": "iter/sec",
            "range": "stddev: 0.0018472256377965294",
            "extra": "mean: 109.65452179999602 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.8568192690151172,
            "unit": "iter/sec",
            "range": "stddev: 0.01678048739338551",
            "extra": "mean: 1.1671072724000056 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.424197473254785,
            "unit": "iter/sec",
            "range": "stddev: 0.04305069661997312",
            "extra": "mean: 2.3573926368000118 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.8784405768976266,
            "unit": "iter/sec",
            "range": "stddev: 0.01579806982340625",
            "extra": "mean: 1.1383809289999818 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.5655224563497083,
            "unit": "iter/sec",
            "range": "stddev: 0.05553288693539817",
            "extra": "mean: 1.7682763766000107 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.1709039459820237,
            "unit": "iter/sec",
            "range": "stddev: 0.10403812060635005",
            "extra": "mean: 5.85123997139998 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.20395680170008304,
            "unit": "iter/sec",
            "range": "stddev: 0.05759527483627966",
            "extra": "mean: 4.902999025600002 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.20528494776979014,
            "unit": "iter/sec",
            "range": "stddev: 0.08629112261617616",
            "extra": "mean: 4.871277757400003 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 4.366905450017574,
            "unit": "iter/sec",
            "range": "stddev: 0.043607362027240214",
            "extra": "mean: 228.9951113999905 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 4.465446084372981,
            "unit": "iter/sec",
            "range": "stddev: 0.04009313009033253",
            "extra": "mean: 223.94179239998948 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 4.008929627759839,
            "unit": "iter/sec",
            "range": "stddev: 0.04622864457189313",
            "extra": "mean: 249.44314140001325 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 54.77216630116655,
            "unit": "iter/sec",
            "range": "stddev: 0.005409647784755907",
            "extra": "mean: 18.25744840000425 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 58.80162269431657,
            "unit": "iter/sec",
            "range": "stddev: 0.0028707999630982945",
            "extra": "mean: 17.00633339999058 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 63.52242680870035,
            "unit": "iter/sec",
            "range": "stddev: 0.002744681041045139",
            "extra": "mean: 15.742471600015053 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 64.95267554550139,
            "unit": "iter/sec",
            "range": "stddev: 0.0024089501461877663",
            "extra": "mean: 15.395824600011565 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 6.151479723130043,
            "unit": "iter/sec",
            "range": "stddev: 0.010817845961683868",
            "extra": "mean: 162.56251260000454 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 9.59753668548644,
            "unit": "iter/sec",
            "range": "stddev: 0.013030656869548216",
            "extra": "mean: 104.19340219998503 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 6.412418274867262,
            "unit": "iter/sec",
            "range": "stddev: 0.011434265146567873",
            "extra": "mean: 155.9474066000007 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 9.734348917177927,
            "unit": "iter/sec",
            "range": "stddev: 0.007920822876237781",
            "extra": "mean: 102.72900719999143 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 5.926511623314894,
            "unit": "iter/sec",
            "range": "stddev: 0.009924072349060727",
            "extra": "mean: 168.7333229999922 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 8.703268684355612,
            "unit": "iter/sec",
            "range": "stddev: 0.01688372642214129",
            "extra": "mean: 114.89935980001746 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 51.79002838398156,
            "unit": "iter/sec",
            "range": "stddev: 0.0010531907298997412",
            "extra": "mean: 19.30873627999972 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.2982676276591392,
            "unit": "iter/sec",
            "range": "stddev: 0.009808870400570019",
            "extra": "mean: 770.2572094499999 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 3.3633564343243503,
            "unit": "iter/sec",
            "range": "stddev: 0.015783941752592002",
            "extra": "mean: 297.3220410999602 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 231.21715531490517,
            "unit": "iter/sec",
            "range": "stddev: 0.001242211058592015",
            "extra": "mean: 4.324938599984307 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 157.68404771622434,
            "unit": "iter/sec",
            "range": "stddev: 0.002947972839988489",
            "extra": "mean: 6.341795600019395 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "3eab5be403851a55f129ea745c5bbc2e323e57e5",
          "message": "build!: require numpy 2 (#1828)",
          "timestamp": "2026-12-02T20:27:44+01:00",
          "tree_id": "a017a496d72c2f23ff65adc66437c27cbe697756",
          "url": "https://github.com/pymovements/pymovements/commit/3eab5be403851a55f129ea745c5bbc2e323e57e5"
        },
        "date": 1796240256278,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 38.42617219500104,
            "unit": "iter/sec",
            "range": "stddev: 0.004793325324207524",
            "extra": "mean: 26.0239295999952 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 9.115919095605753,
            "unit": "iter/sec",
            "range": "stddev: 0.012355130985292314",
            "extra": "mean: 109.6982091999962 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 17.286673285396496,
            "unit": "iter/sec",
            "range": "stddev: 0.0055301601496433785",
            "extra": "mean: 57.84803030001058 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.870732850882431,
            "unit": "iter/sec",
            "range": "stddev: 0.027198412697699816",
            "extra": "mean: 258.34901000001196 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.29282582379178,
            "unit": "iter/sec",
            "range": "stddev: 0.02943684584736394",
            "extra": "mean: 107.60989379998591 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.242944845410078,
            "unit": "iter/sec",
            "range": "stddev: 0.0055579765559941215",
            "extra": "mean: 108.1906272000083 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 555.3524816648169,
            "unit": "iter/sec",
            "range": "stddev: 0.00013808286997131844",
            "extra": "mean: 1.8006581999998161 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 531.6828197251464,
            "unit": "iter/sec",
            "range": "stddev: 0.00010371799543069932",
            "extra": "mean: 1.8808205999903294 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 436.33923944917956,
            "unit": "iter/sec",
            "range": "stddev: 0.00005758628915413658",
            "extra": "mean: 2.2917947999872013 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 364.20913879352497,
            "unit": "iter/sec",
            "range": "stddev: 0.000050547581696524407",
            "extra": "mean: 2.745675200003461 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 560.975451035503,
            "unit": "iter/sec",
            "range": "stddev: 0.00008874535845560674",
            "extra": "mean: 1.7826092000177596 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 581.3381613869456,
            "unit": "iter/sec",
            "range": "stddev: 0.000052014561220342694",
            "extra": "mean: 1.7201691999957802 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 228.91010041063515,
            "unit": "iter/sec",
            "range": "stddev: 0.00012094857781648931",
            "extra": "mean: 4.368527200006156 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 248.92628137790433,
            "unit": "iter/sec",
            "range": "stddev: 0.00005880372412474584",
            "extra": "mean: 4.017253600000004 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 142.49088022744883,
            "unit": "iter/sec",
            "range": "stddev: 0.0004150287794318084",
            "extra": "mean: 7.017992999999478 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 143.88531028528354,
            "unit": "iter/sec",
            "range": "stddev: 0.00007764554835350111",
            "extra": "mean: 6.949979800003803 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 11.673766363416464,
            "unit": "iter/sec",
            "range": "stddev: 0.0057313996883555625",
            "extra": "mean: 85.66215639999655 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 9.467523043510326,
            "unit": "iter/sec",
            "range": "stddev: 0.0003588593987474416",
            "extra": "mean: 105.62424780000583 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 106.15677670158347,
            "unit": "iter/sec",
            "range": "stddev: 0.001386943899846231",
            "extra": "mean: 9.42002979999188 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 66.62781021614954,
            "unit": "iter/sec",
            "range": "stddev: 0.00026852879133917374",
            "extra": "mean: 15.008747799993216 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 14.169957674760894,
            "unit": "iter/sec",
            "range": "stddev: 0.0010485117227766595",
            "extra": "mean: 70.57184100000313 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 17.364804327637188,
            "unit": "iter/sec",
            "range": "stddev: 0.00046087805921623366",
            "extra": "mean: 57.587749399999666 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 31.039020213843553,
            "unit": "iter/sec",
            "range": "stddev: 0.005384238725759978",
            "extra": "mean: 32.21751180000183 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 21.46198703720996,
            "unit": "iter/sec",
            "range": "stddev: 0.0016675655114106944",
            "extra": "mean: 46.59400819999746 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 198.0720067008949,
            "unit": "iter/sec",
            "range": "stddev: 0.00011618534941672995",
            "extra": "mean: 5.048669000007067 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 194.55849463395077,
            "unit": "iter/sec",
            "range": "stddev: 0.00023075564720600002",
            "extra": "mean: 5.139842400001271 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 6.741491696474162,
            "unit": "iter/sec",
            "range": "stddev: 0.0009649272021106534",
            "extra": "mean: 148.33512300000393 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 6.862154064746446,
            "unit": "iter/sec",
            "range": "stddev: 0.00044198651348440404",
            "extra": "mean: 145.72683599999436 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.7383573023665414,
            "unit": "iter/sec",
            "range": "stddev: 0.01128624105128954",
            "extra": "mean: 1.3543578383999944 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.3498514234776663,
            "unit": "iter/sec",
            "range": "stddev: 0.015895883349954256",
            "extra": "mean: 2.858356241799993 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.9021709487156654,
            "unit": "iter/sec",
            "range": "stddev: 0.01422878605314535",
            "extra": "mean: 1.108437377000007 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.5849739960947963,
            "unit": "iter/sec",
            "range": "stddev: 0.018172118578766914",
            "extra": "mean: 1.7094776975999935 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.1469175702969,
            "unit": "iter/sec",
            "range": "stddev: 0.03586604584038969",
            "extra": "mean: 6.806537829199999 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.17353368658639545,
            "unit": "iter/sec",
            "range": "stddev: 0.04665881070037698",
            "extra": "mean: 5.76256990600001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.17258719905617634,
            "unit": "iter/sec",
            "range": "stddev: 0.12743023298111797",
            "extra": "mean: 5.794172484800015 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.4556235090557794,
            "unit": "iter/sec",
            "range": "stddev: 0.0374687304724427",
            "extra": "mean: 289.3833767999922 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.3796968437886656,
            "unit": "iter/sec",
            "range": "stddev: 0.043326776664642734",
            "extra": "mean: 295.8845264000047 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.171517199766664,
            "unit": "iter/sec",
            "range": "stddev: 0.04635941258164709",
            "extra": "mean: 315.30650380000225 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 44.868895823382324,
            "unit": "iter/sec",
            "range": "stddev: 0.003476944434928299",
            "extra": "mean: 22.287154200012083 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 41.79093549593567,
            "unit": "iter/sec",
            "range": "stddev: 0.003088894070185436",
            "extra": "mean: 23.928634000003512 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 45.611674771608605,
            "unit": "iter/sec",
            "range": "stddev: 0.004219792049103519",
            "extra": "mean: 21.924211399982596 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 40.91761181577594,
            "unit": "iter/sec",
            "range": "stddev: 0.0028367291595797098",
            "extra": "mean: 24.43935399999191 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 5.025540646884073,
            "unit": "iter/sec",
            "range": "stddev: 0.012296786717915426",
            "extra": "mean: 198.9835661999905 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 8.412272868129024,
            "unit": "iter/sec",
            "range": "stddev: 0.003909562634905038",
            "extra": "mean: 118.87393759998304 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 5.115467080019297,
            "unit": "iter/sec",
            "range": "stddev: 0.012937529826350795",
            "extra": "mean: 195.48557040000105 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 8.725473079094325,
            "unit": "iter/sec",
            "range": "stddev: 0.002483482670031715",
            "extra": "mean: 114.60696640001515 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 5.095928416588731,
            "unit": "iter/sec",
            "range": "stddev: 0.016700233489998217",
            "extra": "mean: 196.23509559999093 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 9.108136518405438,
            "unit": "iter/sec",
            "range": "stddev: 0.0050481082406168415",
            "extra": "mean: 109.79194239998833 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 47.49072379363414,
            "unit": "iter/sec",
            "range": "stddev: 0.0004768968543017207",
            "extra": "mean: 21.05674372000294 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.122102871770051,
            "unit": "iter/sec",
            "range": "stddev: 0.011669634089409797",
            "extra": "mean: 891.1838880000005 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 3.3593257512870993,
            "unit": "iter/sec",
            "range": "stddev: 0.006491174455716302",
            "extra": "mean: 297.6787826000077 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 176.26101803212094,
            "unit": "iter/sec",
            "range": "stddev: 0.0018935939252397213",
            "extra": "mean: 5.673404200001642 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 151.84528847946325,
            "unit": "iter/sec",
            "range": "stddev: 0.0018709102634652643",
            "extra": "mean: 6.585650500016982 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "39366189+M-Colley@users.noreply.github.com",
            "name": "Mark Colley",
            "username": "M-Colley"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "b0db0ad83e0460f3262b1a45e3312f39473a2e79",
          "message": "fix: suggest transforms for missing detection columns (#1856)",
          "timestamp": "2026-12-02T20:53:34+01:00",
          "tree_id": "0012411ea9b7871874398afe3c8aa5e9babb90c3",
          "url": "https://github.com/pymovements/pymovements/commit/b0db0ad83e0460f3262b1a45e3312f39473a2e79"
        },
        "date": 1796242157007,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.912619705365863,
            "unit": "iter/sec",
            "range": "stddev: 0.006332512750850331",
            "extra": "mean: 34.58697309999934 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.108478514844636,
            "unit": "iter/sec",
            "range": "stddev: 0.018451624943673195",
            "extra": "mean: 140.67707989996734 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.400347111333286,
            "unit": "iter/sec",
            "range": "stddev: 0.00743703292566644",
            "extra": "mean: 74.6249326000111 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.1132950467677425,
            "unit": "iter/sec",
            "range": "stddev: 0.043941306314996806",
            "extra": "mean: 321.2030934999916 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.549702055461965,
            "unit": "iter/sec",
            "range": "stddev: 0.04350607386988619",
            "extra": "mean: 132.455558200013 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.183256366803937,
            "unit": "iter/sec",
            "range": "stddev: 0.024997475936295904",
            "extra": "mean: 122.20074200004092 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 312.01028036298584,
            "unit": "iter/sec",
            "range": "stddev: 0.0002740462150918532",
            "extra": "mean: 3.2050226000137627 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 321.82381935460853,
            "unit": "iter/sec",
            "range": "stddev: 0.00003631204641618785",
            "extra": "mean: 3.107290199977797 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 257.21299839248985,
            "unit": "iter/sec",
            "range": "stddev: 0.00005021441372596646",
            "extra": "mean: 3.887828400002036 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 230.76243215484018,
            "unit": "iter/sec",
            "range": "stddev: 0.00012759209909400434",
            "extra": "mean: 4.3334609999647 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 342.80444891184004,
            "unit": "iter/sec",
            "range": "stddev: 0.000022703531041540402",
            "extra": "mean: 2.917115000036574 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 341.0160847047687,
            "unit": "iter/sec",
            "range": "stddev: 0.000033671967939312235",
            "extra": "mean: 2.9324130000077275 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 136.83701031709438,
            "unit": "iter/sec",
            "range": "stddev: 0.001478040660124723",
            "extra": "mean: 7.307964400001765 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 141.20909952579285,
            "unit": "iter/sec",
            "range": "stddev: 0.0013632452363337509",
            "extra": "mean: 7.0816965999938475 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 88.08330792439683,
            "unit": "iter/sec",
            "range": "stddev: 0.00007791503821242151",
            "extra": "mean: 11.352888799979155 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 76.2366305725067,
            "unit": "iter/sec",
            "range": "stddev: 0.002350147578336744",
            "extra": "mean: 13.117054000031203 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 7.064266392083302,
            "unit": "iter/sec",
            "range": "stddev: 0.004727917604652181",
            "extra": "mean: 141.5575156000159 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 25.081987876568032,
            "unit": "iter/sec",
            "range": "stddev: 0.0002615555589118484",
            "extra": "mean: 39.86924819998876 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 56.07856670003463,
            "unit": "iter/sec",
            "range": "stddev: 0.0024892480536243752",
            "extra": "mean: 17.832124799997473 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 41.67267239327283,
            "unit": "iter/sec",
            "range": "stddev: 0.00029255760961727136",
            "extra": "mean: 23.99654120001742 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 16.018946851513412,
            "unit": "iter/sec",
            "range": "stddev: 0.0008906816132712428",
            "extra": "mean: 62.42607639999278 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 8.491217142661299,
            "unit": "iter/sec",
            "range": "stddev: 0.0006503384519014452",
            "extra": "mean: 117.76874660004069 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 16.816376193410864,
            "unit": "iter/sec",
            "range": "stddev: 0.0018658319580580058",
            "extra": "mean: 59.465843800035145 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 10.799479599864167,
            "unit": "iter/sec",
            "range": "stddev: 0.0021050727717487143",
            "extra": "mean: 92.59705439997106 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 97.33616420687412,
            "unit": "iter/sec",
            "range": "stddev: 0.003698494865076442",
            "extra": "mean: 10.273673799952121 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 125.72260007284041,
            "unit": "iter/sec",
            "range": "stddev: 0.00015374894825015374",
            "extra": "mean: 7.954019400017387 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 2.567927207230467,
            "unit": "iter/sec",
            "range": "stddev: 0.0020347735229145824",
            "extra": "mean: 389.4191381999917 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 2.5776710278283006,
            "unit": "iter/sec",
            "range": "stddev: 0.007102624096824429",
            "extra": "mean: 387.9470999999967 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.3711185253595661,
            "unit": "iter/sec",
            "range": "stddev: 0.013230847373984124",
            "extra": "mean: 2.6945569451999973 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.17104959775370426,
            "unit": "iter/sec",
            "range": "stddev: 0.05710166413152998",
            "extra": "mean: 5.846257536600047 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5155501271802314,
            "unit": "iter/sec",
            "range": "stddev: 0.006534404665989928",
            "extra": "mean: 1.9396755956000562 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.3343932963697583,
            "unit": "iter/sec",
            "range": "stddev: 0.025626882360800244",
            "extra": "mean: 2.99049057159998 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.08363877112559158,
            "unit": "iter/sec",
            "range": "stddev: 0.09097215964103479",
            "extra": "mean: 11.956177578200004 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.09798472057516668,
            "unit": "iter/sec",
            "range": "stddev: 0.048703076822683385",
            "extra": "mean: 10.205672824599969 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.101032977637806,
            "unit": "iter/sec",
            "range": "stddev: 0.03560526379297929",
            "extra": "mean: 9.897758369400027 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.841928750723696,
            "unit": "iter/sec",
            "range": "stddev: 0.06677934639632936",
            "extra": "mean: 351.8737054000212 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.017408945133126,
            "unit": "iter/sec",
            "range": "stddev: 0.06630612810478784",
            "extra": "mean: 331.4101662000212 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.5364311383680915,
            "unit": "iter/sec",
            "range": "stddev: 0.06585060160987677",
            "extra": "mean: 394.2547404000834 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 31.248681696178327,
            "unit": "iter/sec",
            "range": "stddev: 0.006084781012061781",
            "extra": "mean: 32.00135000006412 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 36.89009041714246,
            "unit": "iter/sec",
            "range": "stddev: 0.004590000518976621",
            "extra": "mean: 27.107550800019453 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 33.512764921656256,
            "unit": "iter/sec",
            "range": "stddev: 0.0026107562251685636",
            "extra": "mean: 29.839376200015977 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 37.13098337567116,
            "unit": "iter/sec",
            "range": "stddev: 0.0033478373438310875",
            "extra": "mean: 26.931686400075705 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.901716507192909,
            "unit": "iter/sec",
            "range": "stddev: 0.018794716447480424",
            "extra": "mean: 256.2974521999422 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.412668905626572,
            "unit": "iter/sec",
            "range": "stddev: 0.012910347200289255",
            "extra": "mean: 155.9413116000087 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.9467507639049244,
            "unit": "iter/sec",
            "range": "stddev: 0.01085131324454148",
            "extra": "mean: 253.37297940004643 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.409881539017395,
            "unit": "iter/sec",
            "range": "stddev: 0.011778933422185524",
            "extra": "mean: 156.00912340000832 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.747239717648259,
            "unit": "iter/sec",
            "range": "stddev: 0.010215692704325898",
            "extra": "mean: 266.8630979999307 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.41905879975494,
            "unit": "iter/sec",
            "range": "stddev: 0.015590356104739288",
            "extra": "mean: 155.78607879992887 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.540390052820484,
            "unit": "iter/sec",
            "range": "stddev: 0.0013399343558989593",
            "extra": "mean: 37.67842138001015 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6358770613431164,
            "unit": "iter/sec",
            "range": "stddev: 0.008766737341669552",
            "extra": "mean: 1.572631033250002 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.2766099067442838,
            "unit": "iter/sec",
            "range": "stddev: 0.007736347187636357",
            "extra": "mean: 439.2496040000424 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 139.3699300093822,
            "unit": "iter/sec",
            "range": "stddev: 0.0017620582950601594",
            "extra": "mean: 7.17514890000075 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 106.21005970726142,
            "unit": "iter/sec",
            "range": "stddev: 0.0024207259649433994",
            "extra": "mean: 9.415303999981006 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "c32e2bb99c65662112ed5be200606a4c53b79146",
          "message": "ci: run pull request workflows for every base branch (#1851)",
          "timestamp": "2026-12-02T20:34:12Z",
          "tree_id": "36b9de66f0d88a72cf99914cc67011e7f98c4220",
          "url": "https://github.com/pymovements/pymovements/commit/c32e2bb99c65662112ed5be200606a4c53b79146"
        },
        "date": 1796244361509,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 36.28096628998638,
            "unit": "iter/sec",
            "range": "stddev: 0.004328828023405389",
            "extra": "mean: 27.562661700000035 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 8.43334803400802,
            "unit": "iter/sec",
            "range": "stddev: 0.0160809912162677",
            "extra": "mean: 118.57686840000383 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 16.932896387846863,
            "unit": "iter/sec",
            "range": "stddev: 0.007196889028671546",
            "extra": "mean: 59.056641999990234 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.8677794863887596,
            "unit": "iter/sec",
            "range": "stddev: 0.03099787903434045",
            "extra": "mean: 258.5462804999963 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.638477610711778,
            "unit": "iter/sec",
            "range": "stddev: 0.03312521921227656",
            "extra": "mean: 103.75082460000158 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 10.317153295356174,
            "unit": "iter/sec",
            "range": "stddev: 0.020043516812155375",
            "extra": "mean: 96.92596119998598 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 460.65075210245794,
            "unit": "iter/sec",
            "range": "stddev: 0.00013492791824401556",
            "extra": "mean: 2.170842000009543 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 439.19244455353964,
            "unit": "iter/sec",
            "range": "stddev: 0.000021867653739751795",
            "extra": "mean: 2.2769062000065787 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 360.52722925087534,
            "unit": "iter/sec",
            "range": "stddev: 0.000023771357818484793",
            "extra": "mean: 2.773715600005744 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 305.12505122996345,
            "unit": "iter/sec",
            "range": "stddev: 0.00014698500998498444",
            "extra": "mean: 3.2773448000057215 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 487.57436240343674,
            "unit": "iter/sec",
            "range": "stddev: 0.00007823398002543419",
            "extra": "mean: 2.050969200001873 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 482.84551290437395,
            "unit": "iter/sec",
            "range": "stddev: 0.00006174925844700633",
            "extra": "mean: 2.0710557999905177 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 190.56494655350187,
            "unit": "iter/sec",
            "range": "stddev: 0.00009662348792603408",
            "extra": "mean: 5.247554800007492 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 178.28903783772108,
            "unit": "iter/sec",
            "range": "stddev: 0.0008363757653031733",
            "extra": "mean: 5.608869800005323 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 122.20097744636014,
            "unit": "iter/sec",
            "range": "stddev: 0.0000456733753346089",
            "extra": "mean: 8.183240600010322 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 119.21988326338916,
            "unit": "iter/sec",
            "range": "stddev: 0.00008038253677535316",
            "extra": "mean: 8.387862599988694 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 9.653926468722037,
            "unit": "iter/sec",
            "range": "stddev: 0.002753644902628107",
            "extra": "mean: 103.58479559999978 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 7.398012950243052,
            "unit": "iter/sec",
            "range": "stddev: 0.0030158388998544053",
            "extra": "mean: 135.1714313999878 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 97.3345043322225,
            "unit": "iter/sec",
            "range": "stddev: 0.001166338770160953",
            "extra": "mean: 10.27384900000925 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 58.59661436731763,
            "unit": "iter/sec",
            "range": "stddev: 0.00012411727255307107",
            "extra": "mean: 17.065832399998726 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 11.89477258978015,
            "unit": "iter/sec",
            "range": "stddev: 0.0007225337384870612",
            "extra": "mean: 84.07054379998726 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 14.514322790335894,
            "unit": "iter/sec",
            "range": "stddev: 0.0002819436177592863",
            "extra": "mean: 68.89746179999747 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 27.17036140470024,
            "unit": "iter/sec",
            "range": "stddev: 0.0025625504813619805",
            "extra": "mean: 36.804810400019505 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 18.15023301432218,
            "unit": "iter/sec",
            "range": "stddev: 0.002665554033655154",
            "extra": "mean: 55.09571140000844 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 169.02905619600702,
            "unit": "iter/sec",
            "range": "stddev: 0.0002794468359787753",
            "extra": "mean: 5.916142600005969 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 160.26287213781563,
            "unit": "iter/sec",
            "range": "stddev: 0.00010408558408269337",
            "extra": "mean: 6.23974839999164 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 4.956750119711058,
            "unit": "iter/sec",
            "range": "stddev: 0.0008645389453217022",
            "extra": "mean: 201.74509020000642 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 4.617659919712776,
            "unit": "iter/sec",
            "range": "stddev: 0.021834909499591326",
            "extra": "mean: 216.55990639999345 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.548243719167741,
            "unit": "iter/sec",
            "range": "stddev: 0.013581894410947835",
            "extra": "mean: 1.8240063041999748 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.2615728095614808,
            "unit": "iter/sec",
            "range": "stddev: 0.06617016360418979",
            "extra": "mean: 3.823027331000003 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6430501502901491,
            "unit": "iter/sec",
            "range": "stddev: 0.01316748533853363",
            "extra": "mean: 1.555088665400035 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.42396734829644567,
            "unit": "iter/sec",
            "range": "stddev: 0.008368071067985376",
            "extra": "mean: 2.3586722044 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11683941741056049,
            "unit": "iter/sec",
            "range": "stddev: 0.032208738770696",
            "extra": "mean: 8.558755445400015 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.13585370916247688,
            "unit": "iter/sec",
            "range": "stddev: 0.06739014436219816",
            "extra": "mean: 7.36085901639999 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.13903888897819966,
            "unit": "iter/sec",
            "range": "stddev: 0.034076552899942346",
            "extra": "mean: 7.192232384399972 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.456679770534331,
            "unit": "iter/sec",
            "range": "stddev: 0.04997576115846992",
            "extra": "mean: 289.2949495999801 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.6526895995069935,
            "unit": "iter/sec",
            "range": "stddev: 0.051329162748620795",
            "extra": "mean: 273.7708674000032 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.0982875062262694,
            "unit": "iter/sec",
            "range": "stddev: 0.04602721582853245",
            "extra": "mean: 322.7589427999874 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 36.532761528391234,
            "unit": "iter/sec",
            "range": "stddev: 0.0058988127679506",
            "extra": "mean: 27.37269120000292 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 43.502755190430875,
            "unit": "iter/sec",
            "range": "stddev: 0.0045805622122721225",
            "extra": "mean: 22.987049800008208 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 41.73528085954283,
            "unit": "iter/sec",
            "range": "stddev: 0.004799727492715975",
            "extra": "mean: 23.960543200018947 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 52.33874422432339,
            "unit": "iter/sec",
            "range": "stddev: 0.0033391434743825655",
            "extra": "mean: 19.106304800016005 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.967846863076037,
            "unit": "iter/sec",
            "range": "stddev: 0.015074727586761648",
            "extra": "mean: 201.29444960000455 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 7.970912825492409,
            "unit": "iter/sec",
            "range": "stddev: 0.014290643386223661",
            "extra": "mean: 125.45614560001466 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.988405668194372,
            "unit": "iter/sec",
            "range": "stddev: 0.011087456101050715",
            "extra": "mean: 200.4648512000358 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.841984132651074,
            "unit": "iter/sec",
            "range": "stddev: 0.011869423769891889",
            "extra": "mean: 127.51874820000921 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.704087237832008,
            "unit": "iter/sec",
            "range": "stddev: 0.008727718809910589",
            "extra": "mean: 212.58109160000913 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 7.433539138744675,
            "unit": "iter/sec",
            "range": "stddev: 0.011856048495079341",
            "extra": "mean: 134.52542339998672 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 37.37971147172512,
            "unit": "iter/sec",
            "range": "stddev: 0.00037413226765847996",
            "extra": "mean: 26.752480439995452 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.9192794522826195,
            "unit": "iter/sec",
            "range": "stddev: 0.0041757146857311364",
            "extra": "mean: 1.0878084977500009 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.88450369996027,
            "unit": "iter/sec",
            "range": "stddev: 0.0068292173472909515",
            "extra": "mean: 346.6800892000151 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 172.9418800799736,
            "unit": "iter/sec",
            "range": "stddev: 0.0014364898004088319",
            "extra": "mean: 5.78228939998553 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 126.18750168083425,
            "unit": "iter/sec",
            "range": "stddev: 0.00220218514027754",
            "extra": "mean: 7.924715099989044 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "33de7d563d15a7eaecb4ed8dffd313352a7e5332",
          "message": "feat!: add the `offset` event measure and select event samples by onset and duration (#1848)",
          "timestamp": "2026-12-03T10:34:03Z",
          "tree_id": "de701a32d0bdfcec22c7d51892fcdb496e2024d5",
          "url": "https://github.com/pymovements/pymovements/commit/33de7d563d15a7eaecb4ed8dffd313352a7e5332"
        },
        "date": 1796294746342,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 36.193926333403795,
            "unit": "iter/sec",
            "range": "stddev: 0.004987001234489425",
            "extra": "mean: 27.628945000009253 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 8.846905697372478,
            "unit": "iter/sec",
            "range": "stddev: 0.014610667854623945",
            "extra": "mean: 113.03387129999578 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 16.983505510756054,
            "unit": "iter/sec",
            "range": "stddev: 0.0060478914300636085",
            "extra": "mean: 58.880659199991214 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.828965725046924,
            "unit": "iter/sec",
            "range": "stddev: 0.031540036205206796",
            "extra": "mean: 261.1671328000057 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.919181858896625,
            "unit": "iter/sec",
            "range": "stddev: 0.03475631987824736",
            "extra": "mean: 100.81476620000558 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.613091541805458,
            "unit": "iter/sec",
            "range": "stddev: 0.017230385577314045",
            "extra": "mean: 104.02480779998768 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 467.97839138054655,
            "unit": "iter/sec",
            "range": "stddev: 0.00006008160575290834",
            "extra": "mean: 2.1368507999909525 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 452.9259149969454,
            "unit": "iter/sec",
            "range": "stddev: 0.000037557630969696894",
            "extra": "mean: 2.2078666000084013 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 381.74081753279035,
            "unit": "iter/sec",
            "range": "stddev: 0.000029652548185643048",
            "extra": "mean: 2.6195783999810374 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 312.5721455601172,
            "unit": "iter/sec",
            "range": "stddev: 0.000053231088529295344",
            "extra": "mean: 3.1992613999818786 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 485.0955837128887,
            "unit": "iter/sec",
            "range": "stddev: 0.00006070211525755372",
            "extra": "mean: 2.0614494000255945 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 492.00511370334095,
            "unit": "iter/sec",
            "range": "stddev: 0.00004283176132796192",
            "extra": "mean: 2.0324992000041675 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 191.37297517336125,
            "unit": "iter/sec",
            "range": "stddev: 0.00008342819726619123",
            "extra": "mean: 5.2253982000024735 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 181.8452470034754,
            "unit": "iter/sec",
            "range": "stddev: 0.0007665448889699098",
            "extra": "mean: 5.499181400000452 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 120.28621768703046,
            "unit": "iter/sec",
            "range": "stddev: 0.00022784443707342313",
            "extra": "mean: 8.313504399995963 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 120.42000281230503,
            "unit": "iter/sec",
            "range": "stddev: 0.00008145303022379926",
            "extra": "mean: 8.304268200015485 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 9.335789410238126,
            "unit": "iter/sec",
            "range": "stddev: 0.0101461178807223",
            "extra": "mean: 107.11466980000068 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 7.514484085414643,
            "unit": "iter/sec",
            "range": "stddev: 0.0005014215411601855",
            "extra": "mean: 133.07633480001186 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 97.97391511124106,
            "unit": "iter/sec",
            "range": "stddev: 0.0015522571766468196",
            "extra": "mean: 10.206798400008665 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 58.056816746324465,
            "unit": "iter/sec",
            "range": "stddev: 0.00018457857135591887",
            "extra": "mean: 17.224506200011547 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 11.958043644544967,
            "unit": "iter/sec",
            "range": "stddev: 0.002404703907502953",
            "extra": "mean: 83.62571919999482 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 14.676702047600534,
            "unit": "iter/sec",
            "range": "stddev: 0.0001895461081065683",
            "extra": "mean: 68.13519799998176 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 28.406325488743843,
            "unit": "iter/sec",
            "range": "stddev: 0.0038027808496278355",
            "extra": "mean: 35.203426800001125 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 19.076472266424624,
            "unit": "iter/sec",
            "range": "stddev: 0.002011136897349252",
            "extra": "mean: 52.420593600004395 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 143.24388497587287,
            "unit": "iter/sec",
            "range": "stddev: 0.0018247565248069848",
            "extra": "mean: 6.981100799998785 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 183.32435471794943,
            "unit": "iter/sec",
            "range": "stddev: 0.00004000053288760295",
            "extra": "mean: 5.4548125999872354 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 5.094295620807332,
            "unit": "iter/sec",
            "range": "stddev: 0.0014205476745488797",
            "extra": "mean: 196.29799179999736 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 5.231068724100826,
            "unit": "iter/sec",
            "range": "stddev: 0.0007717766121730806",
            "extra": "mean: 191.1655251999946 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.5547456159230407,
            "unit": "iter/sec",
            "range": "stddev: 0.016890840170798345",
            "extra": "mean: 1.802628035799978 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.2688863220795018,
            "unit": "iter/sec",
            "range": "stddev: 0.013450649855007034",
            "extra": "mean: 3.7190437664000227 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6542795308764259,
            "unit": "iter/sec",
            "range": "stddev: 0.019481419657792865",
            "extra": "mean: 1.5283987238000123 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.4154752962749256,
            "unit": "iter/sec",
            "range": "stddev: 0.00852574449418327",
            "extra": "mean: 2.406881970999996 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11781392611629524,
            "unit": "iter/sec",
            "range": "stddev: 0.047203200103035886",
            "extra": "mean: 8.487960914000018 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.13728700973945104,
            "unit": "iter/sec",
            "range": "stddev: 0.039917047900705487",
            "extra": "mean: 7.284010351000006 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.14009539644774177,
            "unit": "iter/sec",
            "range": "stddev: 0.045339926696079176",
            "extra": "mean: 7.137993291399971 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.3291826970007086,
            "unit": "iter/sec",
            "range": "stddev: 0.043194528310711855",
            "extra": "mean: 300.3740229999721 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.4593986326847266,
            "unit": "iter/sec",
            "range": "stddev: 0.04275242254584964",
            "extra": "mean: 289.06758260002334 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.197469807864346,
            "unit": "iter/sec",
            "range": "stddev: 0.04793455864685277",
            "extra": "mean: 312.74728459998187 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 41.88509639720869,
            "unit": "iter/sec",
            "range": "stddev: 0.005466303817700999",
            "extra": "mean: 23.874840600024072 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 47.6680817317869,
            "unit": "iter/sec",
            "range": "stddev: 0.0030716060565974734",
            "extra": "mean: 20.978398200008996 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 46.245410929178654,
            "unit": "iter/sec",
            "range": "stddev: 0.005825241080270489",
            "extra": "mean: 21.623767199980648 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 48.601247825389514,
            "unit": "iter/sec",
            "range": "stddev: 0.0032296059806912543",
            "extra": "mean: 20.57560339999327 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.805147815591985,
            "unit": "iter/sec",
            "range": "stddev: 0.012953979462951307",
            "extra": "mean: 208.11014319999686 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 7.598333017524258,
            "unit": "iter/sec",
            "range": "stddev: 0.005731798746689644",
            "extra": "mean: 131.6078141999924 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.8921694907776905,
            "unit": "iter/sec",
            "range": "stddev: 0.009079420742204011",
            "extra": "mean: 204.40828999999212 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.586192935861969,
            "unit": "iter/sec",
            "range": "stddev: 0.00949615232732244",
            "extra": "mean: 131.81842440003493 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 5.003297503271851,
            "unit": "iter/sec",
            "range": "stddev: 0.013587978732761455",
            "extra": "mean: 199.8681868000176 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 7.2623650978110605,
            "unit": "iter/sec",
            "range": "stddev: 0.01332385239316158",
            "extra": "mean: 137.69618939998054 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 37.1025276980721,
            "unit": "iter/sec",
            "range": "stddev: 0.0006925464172417787",
            "extra": "mean: 26.95234158000403 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.9184563858543042,
            "unit": "iter/sec",
            "range": "stddev: 0.007221799780501783",
            "extra": "mean: 1.0887833275500043 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.937520964205904,
            "unit": "iter/sec",
            "range": "stddev: 0.0035179167718948938",
            "extra": "mean: 340.4231023999955 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 176.14784497277753,
            "unit": "iter/sec",
            "range": "stddev: 0.0014229771732005832",
            "extra": "mean: 5.677049300004455 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 129.35221368572473,
            "unit": "iter/sec",
            "range": "stddev: 0.0021477916371331995",
            "extra": "mean: 7.730830200011951 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "a620ed10036f36e2773dc5cc1dafc500a3d73438",
          "message": "feat!: move offset consumers to onset and duration (#1849)",
          "timestamp": "2026-12-03T13:48:20+01:00",
          "tree_id": "14ce928543d9431af743c322e3985eba22007135",
          "url": "https://github.com/pymovements/pymovements/commit/a620ed10036f36e2773dc5cc1dafc500a3d73438"
        },
        "date": 1796303053144,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.82959429353197,
            "unit": "iter/sec",
            "range": "stddev: 0.006197497369502875",
            "extra": "mean: 34.686578999981066 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.191648160637815,
            "unit": "iter/sec",
            "range": "stddev: 0.018412653800816494",
            "extra": "mean: 139.050184000007 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.446552082720023,
            "unit": "iter/sec",
            "range": "stddev: 0.007433305709776757",
            "extra": "mean: 74.36850679997633 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.1986884844951273,
            "unit": "iter/sec",
            "range": "stddev: 0.0324829359851977",
            "extra": "mean: 312.6281302000052 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.723621654763562,
            "unit": "iter/sec",
            "range": "stddev: 0.03601259056758458",
            "extra": "mean: 129.47293959994113 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 7.915635310838814,
            "unit": "iter/sec",
            "range": "stddev: 0.01507291133394345",
            "extra": "mean: 126.33224759997574 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 343.46884713208647,
            "unit": "iter/sec",
            "range": "stddev: 0.00007333713588842368",
            "extra": "mean: 2.9114722000258553 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 328.03652752479246,
            "unit": "iter/sec",
            "range": "stddev: 0.000033649958300013435",
            "extra": "mean: 3.0484409999871787 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 276.5469594452471,
            "unit": "iter/sec",
            "range": "stddev: 0.00004811806714708849",
            "extra": "mean: 3.6160223999786467 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 233.857014023612,
            "unit": "iter/sec",
            "range": "stddev: 0.00003563675773457105",
            "extra": "mean: 4.276117199970031 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 350.9980594721397,
            "unit": "iter/sec",
            "range": "stddev: 0.0001331293552656485",
            "extra": "mean: 2.8490185999999085 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 359.1086435050146,
            "unit": "iter/sec",
            "range": "stddev: 0.00005001599734913812",
            "extra": "mean: 2.784672600023441 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 145.319422698772,
            "unit": "iter/sec",
            "range": "stddev: 0.00009656758375156166",
            "extra": "mean: 6.881392600030267 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 93.77789482106456,
            "unit": "iter/sec",
            "range": "stddev: 0.008298961402796777",
            "extra": "mean: 10.66349379998428 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 89.36638021040035,
            "unit": "iter/sec",
            "range": "stddev: 0.0000764514878124197",
            "extra": "mean: 11.189890400009972 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 86.27009236901728,
            "unit": "iter/sec",
            "range": "stddev: 0.00009975637830320052",
            "extra": "mean: 11.591502600026615 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 7.076501586116411,
            "unit": "iter/sec",
            "range": "stddev: 0.0060723678682530445",
            "extra": "mean: 141.31276420002905 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 24.222098114654866,
            "unit": "iter/sec",
            "range": "stddev: 0.002577309468623281",
            "extra": "mean: 41.28461519999291 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 56.44572852705136,
            "unit": "iter/sec",
            "range": "stddev: 0.0024827507440603096",
            "extra": "mean: 17.716132400005336 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 42.59008646574903,
            "unit": "iter/sec",
            "range": "stddev: 0.0000901698878390038",
            "extra": "mean: 23.47964239997964 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 16.129407292799105,
            "unit": "iter/sec",
            "range": "stddev: 0.0002315292837624376",
            "extra": "mean: 61.99855840000055 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 8.422262387616582,
            "unit": "iter/sec",
            "range": "stddev: 0.002172456553371302",
            "extra": "mean: 118.73294300000907 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 16.047567403336505,
            "unit": "iter/sec",
            "range": "stddev: 0.0026418497774563995",
            "extra": "mean: 62.31474060000437 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 10.571129813179894,
            "unit": "iter/sec",
            "range": "stddev: 0.002003512801505341",
            "extra": "mean: 94.59726799998407 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 122.10242997002987,
            "unit": "iter/sec",
            "range": "stddev: 0.0004014709623599301",
            "extra": "mean: 8.189845200013224 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 115.7157600655928,
            "unit": "iter/sec",
            "range": "stddev: 0.0008202155500494207",
            "extra": "mean: 8.641865199979293 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 2.5929090039340985,
            "unit": "iter/sec",
            "range": "stddev: 0.0024690651798931415",
            "extra": "mean: 385.6672171999662 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 2.589858896769395,
            "unit": "iter/sec",
            "range": "stddev: 0.009934467446946618",
            "extra": "mean: 386.12142200001927 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.3722767822615357,
            "unit": "iter/sec",
            "range": "stddev: 0.018055796669108663",
            "extra": "mean: 2.686173426999994 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.1733531801122457,
            "unit": "iter/sec",
            "range": "stddev: 0.043878865941299736",
            "extra": "mean: 5.7685702641999566 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5202903048246639,
            "unit": "iter/sec",
            "range": "stddev: 0.012635289710253338",
            "extra": "mean: 1.9220039096000392 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.33257732704530324,
            "unit": "iter/sec",
            "range": "stddev: 0.008352939056950882",
            "extra": "mean: 3.0068195233999857 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.08483342541685218,
            "unit": "iter/sec",
            "range": "stddev: 0.08170362499740687",
            "extra": "mean: 11.78780645820002 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.08683354893998758,
            "unit": "iter/sec",
            "range": "stddev: 0.06628576376952557",
            "extra": "mean: 11.516286184399997 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.09100381575173645,
            "unit": "iter/sec",
            "range": "stddev: 0.041392860965027437",
            "extra": "mean: 10.9885502244 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.97704172228569,
            "unit": "iter/sec",
            "range": "stddev: 0.05713574077163671",
            "extra": "mean: 335.90392520002297 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.182660089734407,
            "unit": "iter/sec",
            "range": "stddev: 0.06835061462857882",
            "extra": "mean: 314.2025763999982 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.8349836384504976,
            "unit": "iter/sec",
            "range": "stddev: 0.06037095446620568",
            "extra": "mean: 352.73572179999064 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 38.89747109730024,
            "unit": "iter/sec",
            "range": "stddev: 0.004414281358777606",
            "extra": "mean: 25.70861219996914 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 37.22668964830677,
            "unit": "iter/sec",
            "range": "stddev: 0.005304054517974227",
            "extra": "mean: 26.862447600024097 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 37.593405797839544,
            "unit": "iter/sec",
            "range": "stddev: 0.007142239069981345",
            "extra": "mean: 26.60040979999394 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 39.09761882519168,
            "unit": "iter/sec",
            "range": "stddev: 0.004693432148917927",
            "extra": "mean: 25.577005200011627 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.8782163976061477,
            "unit": "iter/sec",
            "range": "stddev: 0.018436011583377376",
            "extra": "mean: 257.85049039998285 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.718477279162586,
            "unit": "iter/sec",
            "range": "stddev: 0.010344869762928657",
            "extra": "mean: 148.84325099997113 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.877828880142653,
            "unit": "iter/sec",
            "range": "stddev: 0.011119882928801022",
            "extra": "mean: 257.87625780001235 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.522074867000061,
            "unit": "iter/sec",
            "range": "stddev: 0.01356542920294791",
            "extra": "mean: 153.3254401999784 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.925172838136536,
            "unit": "iter/sec",
            "range": "stddev: 0.011482738801147035",
            "extra": "mean: 254.7658513999977 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 7.117480457696172,
            "unit": "iter/sec",
            "range": "stddev: 0.004694628810909906",
            "extra": "mean: 140.49915640002837 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.66575253622656,
            "unit": "iter/sec",
            "range": "stddev: 0.001295821499610896",
            "extra": "mean: 37.50128553999957 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6341236535166724,
            "unit": "iter/sec",
            "range": "stddev: 0.009318219403118786",
            "extra": "mean: 1.5769794967500104 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.390688899789845,
            "unit": "iter/sec",
            "range": "stddev: 0.002364705630708641",
            "extra": "mean: 418.2894729999816 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 142.41383706552475,
            "unit": "iter/sec",
            "range": "stddev: 0.0018612031891247173",
            "extra": "mean: 7.021789599980366 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 103.60726514011145,
            "unit": "iter/sec",
            "range": "stddev: 0.002580446096044961",
            "extra": "mean: 9.65183280002293 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "669d921bd3d344c19ad2cfc03a14807a47eec533",
          "message": "feat!: parsers build events from durations, from_asc keeps offsets with parse_offset (#1850)",
          "timestamp": "2026-12-03T13:17:26Z",
          "tree_id": "a7aff4c52e43214e3653886763248a34e8302822",
          "url": "https://github.com/pymovements/pymovements/commit/669d921bd3d344c19ad2cfc03a14807a47eec533"
        },
        "date": 1796304841225,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 25.924294894103546,
            "unit": "iter/sec",
            "range": "stddev: 0.006865043996835255",
            "extra": "mean: 38.57385530001238 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 6.772926147757887,
            "unit": "iter/sec",
            "range": "stddev: 0.01849904761361988",
            "extra": "mean: 147.64667120001604 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.074748437490797,
            "unit": "iter/sec",
            "range": "stddev: 0.00896169131750247",
            "extra": "mean: 76.48330710001119 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 2.6347033338904797,
            "unit": "iter/sec",
            "range": "stddev: 0.051472097767090136",
            "extra": "mean: 379.54937360001395 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.6177640968946445,
            "unit": "iter/sec",
            "range": "stddev: 0.04156496656642607",
            "extra": "mean: 131.27211440003066 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 6.805214546822082,
            "unit": "iter/sec",
            "range": "stddev: 0.025242034719494138",
            "extra": "mean: 146.94613859999208 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 338.2890880556657,
            "unit": "iter/sec",
            "range": "stddev: 0.00005549062557742406",
            "extra": "mean: 2.956051599971943 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 318.31232333888573,
            "unit": "iter/sec",
            "range": "stddev: 0.0001558614165965246",
            "extra": "mean: 3.141568600017308 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 256.08227411196185,
            "unit": "iter/sec",
            "range": "stddev: 0.000534574242770306",
            "extra": "mean: 3.9049950000162426 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 195.31979397320538,
            "unit": "iter/sec",
            "range": "stddev: 0.0015598398951733397",
            "extra": "mean: 5.119808800009196 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 355.4551055238863,
            "unit": "iter/sec",
            "range": "stddev: 0.0000368658426686469",
            "extra": "mean: 2.8132947999893076 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 353.496815241784,
            "unit": "iter/sec",
            "range": "stddev: 0.00006248437627100751",
            "extra": "mean: 2.8288797999948656 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 134.95951632902702,
            "unit": "iter/sec",
            "range": "stddev: 0.0005256705993685895",
            "extra": "mean: 7.409629399990081 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 147.5978726665643,
            "unit": "iter/sec",
            "range": "stddev: 0.0007230081160293248",
            "extra": "mean: 6.775165399972138 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 87.88332553449597,
            "unit": "iter/sec",
            "range": "stddev: 0.00024169429715821197",
            "extra": "mean: 11.3787228000092 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 77.20935257265693,
            "unit": "iter/sec",
            "range": "stddev: 0.002375568921846984",
            "extra": "mean: 12.951798800008874 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 7.1868066730391575,
            "unit": "iter/sec",
            "range": "stddev: 0.0035780649400576174",
            "extra": "mean: 139.14385699999912 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 17.374709717249498,
            "unit": "iter/sec",
            "range": "stddev: 0.022344781214263126",
            "extra": "mean: 57.55491840000104 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 52.55556755333975,
            "unit": "iter/sec",
            "range": "stddev: 0.0030962943822528785",
            "extra": "mean: 19.027479800024594 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 41.18459989528641,
            "unit": "iter/sec",
            "range": "stddev: 0.0005043986856907405",
            "extra": "mean: 24.280920599994715 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 15.49595045100912,
            "unit": "iter/sec",
            "range": "stddev: 0.0013251858413862202",
            "extra": "mean: 64.5329890000312 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 8.318886851476906,
            "unit": "iter/sec",
            "range": "stddev: 0.0012663969443006625",
            "extra": "mean: 120.20839060005528 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 16.396395371849994,
            "unit": "iter/sec",
            "range": "stddev: 0.0034490733029409345",
            "extra": "mean: 60.98901479997494 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 9.863029057933735,
            "unit": "iter/sec",
            "range": "stddev: 0.0013277986593012384",
            "extra": "mean: 101.38873099999728 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 115.01669731890425,
            "unit": "iter/sec",
            "range": "stddev: 0.0001473315755288279",
            "extra": "mean: 8.69438980000723 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 114.85862121203385,
            "unit": "iter/sec",
            "range": "stddev: 0.00022355267985493926",
            "extra": "mean: 8.706355600020288 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 2.5469020843853274,
            "unit": "iter/sec",
            "range": "stddev: 0.0014657286597425225",
            "extra": "mean: 392.6338614000315 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 2.601897156451315,
            "unit": "iter/sec",
            "range": "stddev: 0.0018559062099856023",
            "extra": "mean: 384.33494480000263 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.3608370942202528,
            "unit": "iter/sec",
            "range": "stddev: 0.028161580510734665",
            "extra": "mean: 2.771333701599997 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.169875107868599,
            "unit": "iter/sec",
            "range": "stddev: 0.03678645657201587",
            "extra": "mean: 5.886677645400027 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5068641934378293,
            "unit": "iter/sec",
            "range": "stddev: 0.005134070193648575",
            "extra": "mean: 1.972915058799981 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.32959499055039615,
            "unit": "iter/sec",
            "range": "stddev: 0.0437073136077166",
            "extra": "mean: 3.0340266953999615 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.08464146602122843,
            "unit": "iter/sec",
            "range": "stddev: 0.048985833470743166",
            "extra": "mean: 11.814540165800008 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.08628524868704135,
            "unit": "iter/sec",
            "range": "stddev: 0.08033939019879624",
            "extra": "mean: 11.589466510399983 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.09013877031582622,
            "unit": "iter/sec",
            "range": "stddev: 0.06208607258634394",
            "extra": "mean: 11.094005348599968 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.775311464865521,
            "unit": "iter/sec",
            "range": "stddev: 0.058896010893838516",
            "extra": "mean: 360.31991820004805 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.859960573647375,
            "unit": "iter/sec",
            "range": "stddev: 0.07133750004049136",
            "extra": "mean: 349.65516980000757 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.6111132615078883,
            "unit": "iter/sec",
            "range": "stddev: 0.054697072194948806",
            "extra": "mean: 382.97840800000813 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 34.081127574999854,
            "unit": "iter/sec",
            "range": "stddev: 0.006170359562272772",
            "extra": "mean: 29.34175219993449 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 34.8814137275427,
            "unit": "iter/sec",
            "range": "stddev: 0.004617419507210812",
            "extra": "mean: 28.668562799975916 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 25.952014082338735,
            "unit": "iter/sec",
            "range": "stddev: 0.002808612229484786",
            "extra": "mean: 38.53265480001937 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 35.864063521888724,
            "unit": "iter/sec",
            "range": "stddev: 0.005058756572114251",
            "extra": "mean: 27.88306460001877 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.7129782640987417,
            "unit": "iter/sec",
            "range": "stddev: 0.026104557537534455",
            "extra": "mean: 269.3255733999649 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.2402103891431135,
            "unit": "iter/sec",
            "range": "stddev: 0.014677484149953231",
            "extra": "mean: 160.2510071999859 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.749989963152705,
            "unit": "iter/sec",
            "range": "stddev: 0.008389680744465246",
            "extra": "mean: 266.66738039994016 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.341343735228493,
            "unit": "iter/sec",
            "range": "stddev: 0.00943010310088111",
            "extra": "mean: 157.695283799967 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.8362655559301158,
            "unit": "iter/sec",
            "range": "stddev: 0.012187078407892732",
            "extra": "mean: 260.6701713999428 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.558100478618948,
            "unit": "iter/sec",
            "range": "stddev: 0.015686934175361603",
            "extra": "mean: 152.48317760001555 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.267423294828305,
            "unit": "iter/sec",
            "range": "stddev: 0.0015366579738876",
            "extra": "mean: 38.069969359989955 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6183505087707881,
            "unit": "iter/sec",
            "range": "stddev: 0.005870085798621328",
            "extra": "mean: 1.6172057527499875 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.2680886278668306,
            "unit": "iter/sec",
            "range": "stddev: 0.007430417892809561",
            "extra": "mean: 440.8998782999561 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 127.31981477090297,
            "unit": "iter/sec",
            "range": "stddev: 0.0019719905040303434",
            "extra": "mean: 7.8542369999468065 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 85.83053778279911,
            "unit": "iter/sec",
            "range": "stddev: 0.003958694467234026",
            "extra": "mean: 11.650864899979751 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "a620ed10036f36e2773dc5cc1dafc500a3d73438",
          "message": "feat!: move offset consumers to onset and duration (#1849)",
          "timestamp": "2026-12-03T13:48:20+01:00",
          "tree_id": "14ce928543d9431af743c322e3985eba22007135",
          "url": "https://github.com/pymovements/pymovements/commit/a620ed10036f36e2773dc5cc1dafc500a3d73438"
        },
        "date": 1796304856401,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 46.25208722371436,
            "unit": "iter/sec",
            "range": "stddev: 0.004026463375289343",
            "extra": "mean: 21.62064590000341 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 11.703811269012457,
            "unit": "iter/sec",
            "range": "stddev: 0.012991223415553463",
            "extra": "mean: 85.44225269999401 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 20.653720746518708,
            "unit": "iter/sec",
            "range": "stddev: 0.006738042899262712",
            "extra": "mean: 48.417426200001046 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 4.675846685391304,
            "unit": "iter/sec",
            "range": "stddev: 0.026201872240777194",
            "extra": "mean: 213.86501039999644 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.811538400556474,
            "unit": "iter/sec",
            "range": "stddev: 0.016831234904363467",
            "extra": "mean: 101.92081599999483 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 10.262744843563516,
            "unit": "iter/sec",
            "range": "stddev: 0.024009723815289003",
            "extra": "mean: 97.4398189999988 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 638.04336091754,
            "unit": "iter/sec",
            "range": "stddev: 0.00015639622794104776",
            "extra": "mean: 1.5672915999971337 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 658.8853189009144,
            "unit": "iter/sec",
            "range": "stddev: 0.00004993815770212116",
            "extra": "mean: 1.517714800002068 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 519.9585031560313,
            "unit": "iter/sec",
            "range": "stddev: 0.00004055602904368933",
            "extra": "mean: 1.923230399984277 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 371.8057332882998,
            "unit": "iter/sec",
            "range": "stddev: 0.0008271329239144774",
            "extra": "mean: 2.689576600005239 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 667.0978787313159,
            "unit": "iter/sec",
            "range": "stddev: 0.000040145757899929254",
            "extra": "mean: 1.4990304000093602 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 669.4999009873663,
            "unit": "iter/sec",
            "range": "stddev: 0.00004696246612540395",
            "extra": "mean: 1.4936521999857177 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 285.20886301269974,
            "unit": "iter/sec",
            "range": "stddev: 0.00008451615211398993",
            "extra": "mean: 3.5062024000126257 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 303.59016008525356,
            "unit": "iter/sec",
            "range": "stddev: 0.000049409720693155653",
            "extra": "mean: 3.293914399989717 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 167.6023346330849,
            "unit": "iter/sec",
            "range": "stddev: 0.00005020268771516009",
            "extra": "mean: 5.966504000014083 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 157.69031375862315,
            "unit": "iter/sec",
            "range": "stddev: 0.0003873562613060424",
            "extra": "mean: 6.341543600012756 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 13.458769423256369,
            "unit": "iter/sec",
            "range": "stddev: 0.0008288081650467222",
            "extra": "mean: 74.30099800001244 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 10.500514720531335,
            "unit": "iter/sec",
            "range": "stddev: 0.0008487834365879774",
            "extra": "mean: 95.23342679999587 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 108.02070359366134,
            "unit": "iter/sec",
            "range": "stddev: 0.0011935779513394188",
            "extra": "mean: 9.257484600004773 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 78.69281538692366,
            "unit": "iter/sec",
            "range": "stddev: 0.00011856182140983791",
            "extra": "mean: 12.707640399992215 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 17.674755102386623,
            "unit": "iter/sec",
            "range": "stddev: 0.0005168565367061342",
            "extra": "mean: 56.57787020002161 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 21.372719048388998,
            "unit": "iter/sec",
            "range": "stddev: 0.00029729176301833394",
            "extra": "mean: 46.7886185999987 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 43.011467511011105,
            "unit": "iter/sec",
            "range": "stddev: 0.00336447158307894",
            "extra": "mean: 23.249613600000885 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 32.605925778788745,
            "unit": "iter/sec",
            "range": "stddev: 0.00037456917922224327",
            "extra": "mean: 30.669271799990838 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 267.82073836690444,
            "unit": "iter/sec",
            "range": "stddev: 0.000051784500524501346",
            "extra": "mean: 3.7338407999982337 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 251.4771010476648,
            "unit": "iter/sec",
            "range": "stddev: 0.00034607228597026364",
            "extra": "mean: 3.9765052000120704 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 8.603391616653685,
            "unit": "iter/sec",
            "range": "stddev: 0.002013480201482728",
            "extra": "mean: 116.23323040000741 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 8.720439971449986,
            "unit": "iter/sec",
            "range": "stddev: 0.0005154197910565466",
            "extra": "mean: 114.67311320001272 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.8484969482981641,
            "unit": "iter/sec",
            "range": "stddev: 0.08292756214312293",
            "extra": "mean: 1.1785546218000036 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.40887305822104963,
            "unit": "iter/sec",
            "range": "stddev: 0.036951744013523316",
            "extra": "mean: 2.4457468642000095 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.8744315466545376,
            "unit": "iter/sec",
            "range": "stddev: 0.013684151695455336",
            "extra": "mean: 1.1436000951999858 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.5475322676838135,
            "unit": "iter/sec",
            "range": "stddev: 0.04532272746858654",
            "extra": "mean: 1.8263763782000069 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.16366265099865165,
            "unit": "iter/sec",
            "range": "stddev: 0.09010762704640916",
            "extra": "mean: 6.1101295493999945 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.16934569757832882,
            "unit": "iter/sec",
            "range": "stddev: 0.050925998546721044",
            "extra": "mean: 5.905080638599998 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.17674569453698033,
            "unit": "iter/sec",
            "range": "stddev: 0.07892304348246161",
            "extra": "mean: 5.6578464478000114 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 4.263788953409744,
            "unit": "iter/sec",
            "range": "stddev: 0.04314895521269981",
            "extra": "mean: 234.53318420000642 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 4.310854452340173,
            "unit": "iter/sec",
            "range": "stddev: 0.04516621746803825",
            "extra": "mean: 231.9725731999938 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 4.002494450601631,
            "unit": "iter/sec",
            "range": "stddev: 0.053319331863940195",
            "extra": "mean: 249.8441939999907 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 47.48818871394834,
            "unit": "iter/sec",
            "range": "stddev: 0.0033367990009674623",
            "extra": "mean: 21.057867800004715 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 55.17514560970664,
            "unit": "iter/sec",
            "range": "stddev: 0.0034819576517823884",
            "extra": "mean: 18.12410259999524 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 59.353481988642514,
            "unit": "iter/sec",
            "range": "stddev: 0.004000983651707905",
            "extra": "mean: 16.84821119999924 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 47.63975911777627,
            "unit": "iter/sec",
            "range": "stddev: 0.0038526574063449887",
            "extra": "mean: 20.99087019998933 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 5.681001808947927,
            "unit": "iter/sec",
            "range": "stddev: 0.01564226268843666",
            "extra": "mean: 176.0252915999672 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 9.004073105920408,
            "unit": "iter/sec",
            "range": "stddev: 0.010938917058118412",
            "extra": "mean: 111.06084860000465 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 5.911683858007093,
            "unit": "iter/sec",
            "range": "stddev: 0.010273054091284267",
            "extra": "mean: 169.15654219999396 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 8.346694290305347,
            "unit": "iter/sec",
            "range": "stddev: 0.006709494109938996",
            "extra": "mean: 119.80791020002926 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 5.550057255666779,
            "unit": "iter/sec",
            "range": "stddev: 0.010767312838568728",
            "extra": "mean: 180.17832140001246 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 8.907034505433593,
            "unit": "iter/sec",
            "range": "stddev: 0.007662716397449186",
            "extra": "mean: 112.27081240001553 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 47.918255045018896,
            "unit": "iter/sec",
            "range": "stddev: 0.0006867436656608216",
            "extra": "mean: 20.86887343999706 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.219918281147469,
            "unit": "iter/sec",
            "range": "stddev: 0.016278449872471817",
            "extra": "mean: 819.7270386499895 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 3.3633863993889026,
            "unit": "iter/sec",
            "range": "stddev: 0.009740170333004726",
            "extra": "mean: 297.31939219998367 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 220.1060056923971,
            "unit": "iter/sec",
            "range": "stddev: 0.0013752097574575124",
            "extra": "mean: 4.5432654000251205 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 166.3772672749331,
            "unit": "iter/sec",
            "range": "stddev: 0.0018922766834569096",
            "extra": "mean: 6.010436500002925 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "72870ba75ce4db1cf65c1c924f32075ed1d9c245",
          "message": "feat!: an undeclared `offset` column raises, detectors build events from durations only (#1852)",
          "timestamp": "2026-12-03T14:48:18+01:00",
          "tree_id": "718fb2862c2aedd8993c18751db798e061812cd5",
          "url": "https://github.com/pymovements/pymovements/commit/72870ba75ce4db1cf65c1c924f32075ed1d9c245"
        },
        "date": 1796306396863,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 34.2829971524875,
            "unit": "iter/sec",
            "range": "stddev: 0.0050309218849867885",
            "extra": "mean: 29.1689783000038 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 8.011464906196009,
            "unit": "iter/sec",
            "range": "stddev: 0.015589318838738582",
            "extra": "mean: 124.82111720000262 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 16.526315090322623,
            "unit": "iter/sec",
            "range": "stddev: 0.005955788469778218",
            "extra": "mean: 60.509556700003486 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.643891922375539,
            "unit": "iter/sec",
            "range": "stddev: 0.024996774112123157",
            "extra": "mean: 274.43184959999485 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.194204253877706,
            "unit": "iter/sec",
            "range": "stddev: 0.033881940932694816",
            "extra": "mean: 108.76417059999994 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.484028774149829,
            "unit": "iter/sec",
            "range": "stddev: 0.020478565173524334",
            "extra": "mean: 105.44042239998817 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 451.84824911659496,
            "unit": "iter/sec",
            "range": "stddev: 0.00006806917592791316",
            "extra": "mean: 2.213132399992901 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 419.6518249505879,
            "unit": "iter/sec",
            "range": "stddev: 0.0002153327345155458",
            "extra": "mean: 2.382927800010748 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 366.2163377604029,
            "unit": "iter/sec",
            "range": "stddev: 0.00004250029057299803",
            "extra": "mean: 2.7306264000003466 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 304.893869798917,
            "unit": "iter/sec",
            "range": "stddev: 0.00014180880192310295",
            "extra": "mean: 3.2798297999875103 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 464.82151737074895,
            "unit": "iter/sec",
            "range": "stddev: 0.00019736093571958831",
            "extra": "mean: 2.1513633999916237 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 479.01791364103076,
            "unit": "iter/sec",
            "range": "stddev: 0.00004125240970079932",
            "extra": "mean: 2.087604600001214 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 168.444996644412,
            "unit": "iter/sec",
            "range": "stddev: 0.0005298398694960478",
            "extra": "mean: 5.936656000005769 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 182.2988541781621,
            "unit": "iter/sec",
            "range": "stddev: 0.0007079206121712345",
            "extra": "mean: 5.4854980000186515 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 124.04940937612254,
            "unit": "iter/sec",
            "range": "stddev: 0.00003854930418760782",
            "extra": "mean: 8.061303999988922 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 108.29240187395911,
            "unit": "iter/sec",
            "range": "stddev: 0.0016348608986475068",
            "extra": "mean: 9.23425819997874 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 9.4347955168087,
            "unit": "iter/sec",
            "range": "stddev: 0.008433852681515272",
            "extra": "mean: 105.99063839999872 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 7.167566796942474,
            "unit": "iter/sec",
            "range": "stddev: 0.005265287053180615",
            "extra": "mean: 139.5173603999865 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 91.87433435901441,
            "unit": "iter/sec",
            "range": "stddev: 0.0013924523943076826",
            "extra": "mean: 10.884432599993943 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 56.58418563453028,
            "unit": "iter/sec",
            "range": "stddev: 0.0001694787511190409",
            "extra": "mean: 17.672782399995413 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 11.964506411142079,
            "unit": "iter/sec",
            "range": "stddev: 0.002222933798072436",
            "extra": "mean: 83.58054780001112 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 14.593994787715852,
            "unit": "iter/sec",
            "range": "stddev: 0.0004970418159644366",
            "extra": "mean: 68.52133460001824 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 27.44390980780759,
            "unit": "iter/sec",
            "range": "stddev: 0.002016201049506413",
            "extra": "mean: 36.43795680000039 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 19.088186934978935,
            "unit": "iter/sec",
            "range": "stddev: 0.0019413343628368633",
            "extra": "mean: 52.388422400008494 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 159.75472920328446,
            "unit": "iter/sec",
            "range": "stddev: 0.0004224923243733678",
            "extra": "mean: 6.259595599999557 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 180.00544840455223,
            "unit": "iter/sec",
            "range": "stddev: 0.00010218628904791096",
            "extra": "mean: 5.555387400011114 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 5.027036402151043,
            "unit": "iter/sec",
            "range": "stddev: 0.004053590997258025",
            "extra": "mean: 198.92436019999877 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 5.1959795725633535,
            "unit": "iter/sec",
            "range": "stddev: 0.0012938166034223845",
            "extra": "mean: 192.45649179999873 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.5566702316563039,
            "unit": "iter/sec",
            "range": "stddev: 0.007613326532922495",
            "extra": "mean: 1.796395681200022 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.26682776927603563,
            "unit": "iter/sec",
            "range": "stddev: 0.021418446858648865",
            "extra": "mean: 3.747735862400032 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.661446222113832,
            "unit": "iter/sec",
            "range": "stddev: 0.018052469611108762",
            "extra": "mean: 1.5118387051999889 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.42157377074357116,
            "unit": "iter/sec",
            "range": "stddev: 0.013381909599504409",
            "extra": "mean: 2.3720640831999615 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.15122128440294172,
            "unit": "iter/sec",
            "range": "stddev: 0.03461232176064067",
            "extra": "mean: 6.612825727199993 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.15539958474679924,
            "unit": "iter/sec",
            "range": "stddev: 0.03885089455291924",
            "extra": "mean: 6.435023630399996 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.15328617471190092,
            "unit": "iter/sec",
            "range": "stddev: 0.06826515052057962",
            "extra": "mean: 6.523745549 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.250284309194123,
            "unit": "iter/sec",
            "range": "stddev: 0.04060706430343096",
            "extra": "mean: 307.6653931999999 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.273141121311507,
            "unit": "iter/sec",
            "range": "stddev: 0.0443394279273061",
            "extra": "mean: 305.5169217999719 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.809207530292223,
            "unit": "iter/sec",
            "range": "stddev: 0.04879645452163587",
            "extra": "mean: 355.972276600005 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 43.996212594813,
            "unit": "iter/sec",
            "range": "stddev: 0.0015852792647622843",
            "extra": "mean: 22.729229200012924 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 43.93348705538629,
            "unit": "iter/sec",
            "range": "stddev: 0.003912863165435672",
            "extra": "mean: 22.761680600024192 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 48.825029092642716,
            "unit": "iter/sec",
            "range": "stddev: 0.005622965477859643",
            "extra": "mean: 20.4812985999979 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 47.476596127094986,
            "unit": "iter/sec",
            "range": "stddev: 0.003909317730523689",
            "extra": "mean: 21.063009599993165 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.81845179472139,
            "unit": "iter/sec",
            "range": "stddev: 0.014472729016924354",
            "extra": "mean: 207.53554100001566 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 7.880475615891745,
            "unit": "iter/sec",
            "range": "stddev: 0.009591754976490887",
            "extra": "mean: 126.8958942000154 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.719102871890397,
            "unit": "iter/sec",
            "range": "stddev: 0.021547163955747028",
            "extra": "mean: 211.90468340000734 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.069039755565519,
            "unit": "iter/sec",
            "range": "stddev: 0.0017092703532582483",
            "extra": "mean: 141.46192900000187 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.805996456388465,
            "unit": "iter/sec",
            "range": "stddev: 0.012106064699111685",
            "extra": "mean: 208.07339520001733 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 7.765426084145427,
            "unit": "iter/sec",
            "range": "stddev: 0.00845223958213459",
            "extra": "mean: 128.7759344000051 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 37.24215155229112,
            "unit": "iter/sec",
            "range": "stddev: 0.0007960084149545677",
            "extra": "mean: 26.851295060005214 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.907802254534604,
            "unit": "iter/sec",
            "range": "stddev: 0.004089537762067045",
            "extra": "mean: 1.1015614854500029 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.5491331684769145,
            "unit": "iter/sec",
            "range": "stddev: 0.01111901327518409",
            "extra": "mean: 392.29021549999743 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 172.15579686427301,
            "unit": "iter/sec",
            "range": "stddev: 0.0016612656626093895",
            "extra": "mean: 5.808692000005067 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 96.35372268680068,
            "unit": "iter/sec",
            "range": "stddev: 0.0036988906553414957",
            "extra": "mean: 10.378426199997648 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "112036dfb0bd5f746b4e26d699b4da6ee33d59a2",
          "message": "docs: add Jana Hofmann to the core contributor code owners (#1884)",
          "timestamp": "2026-12-03T14:34:36Z",
          "tree_id": "df7de4ce853e87dec8bc6616b4654d94f692071f",
          "url": "https://github.com/pymovements/pymovements/commit/112036dfb0bd5f746b4e26d699b4da6ee33d59a2"
        },
        "date": 1796309038553,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 35.47026385367705,
            "unit": "iter/sec",
            "range": "stddev: 0.004723178057255163",
            "extra": "mean: 28.192629300002636 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 8.80051784359071,
            "unit": "iter/sec",
            "range": "stddev: 0.013371773586391597",
            "extra": "mean: 113.62967700000581 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 15.988700107716516,
            "unit": "iter/sec",
            "range": "stddev: 0.0068756940768606506",
            "extra": "mean: 62.54417139998622 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.710216715691355,
            "unit": "iter/sec",
            "range": "stddev: 0.025005109318488844",
            "extra": "mean: 269.5260349000023 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 8.810142923018741,
            "unit": "iter/sec",
            "range": "stddev: 0.025979550018142974",
            "extra": "mean: 113.50553660000742 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.965318347338881,
            "unit": "iter/sec",
            "range": "stddev: 0.007568971374788411",
            "extra": "mean: 111.54093599998305 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 528.3275495554798,
            "unit": "iter/sec",
            "range": "stddev: 0.0001352610392224093",
            "extra": "mean: 1.8927652000002126 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 510.04601941005853,
            "unit": "iter/sec",
            "range": "stddev: 0.0001266693373218098",
            "extra": "mean: 1.9606074000080298 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 418.4059103029133,
            "unit": "iter/sec",
            "range": "stddev: 0.00023380884128173813",
            "extra": "mean: 2.390023599991764 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 354.28205485427276,
            "unit": "iter/sec",
            "range": "stddev: 0.00012352392949899918",
            "extra": "mean: 2.8226098000118327 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 569.6591125732941,
            "unit": "iter/sec",
            "range": "stddev: 0.00017149725177811675",
            "extra": "mean: 1.7554357999870263 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 559.6572211425378,
            "unit": "iter/sec",
            "range": "stddev: 0.00008451868013764542",
            "extra": "mean: 1.7868080000084774 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 230.03712523162787,
            "unit": "iter/sec",
            "range": "stddev: 0.00008801938951494048",
            "extra": "mean: 4.347124399998847 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 243.19851574950147,
            "unit": "iter/sec",
            "range": "stddev: 0.00009393751152869511",
            "extra": "mean: 4.111867200003871 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 133.62261382117075,
            "unit": "iter/sec",
            "range": "stddev: 0.0010487572694259598",
            "extra": "mean: 7.483763199979876 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 138.4551282020285,
            "unit": "iter/sec",
            "range": "stddev: 0.0002656711163642593",
            "extra": "mean: 7.222556600004282 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 11.095630044250518,
            "unit": "iter/sec",
            "range": "stddev: 0.0023905720370553667",
            "extra": "mean: 90.12557159998096 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 7.904168645264099,
            "unit": "iter/sec",
            "range": "stddev: 0.015485393905683377",
            "extra": "mean: 126.51551920000657 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 107.67351684130605,
            "unit": "iter/sec",
            "range": "stddev: 0.0007215692772961726",
            "extra": "mean: 9.287334800012559 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 64.23749991242953,
            "unit": "iter/sec",
            "range": "stddev: 0.00029829915044398515",
            "extra": "mean: 15.567231000011361 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 13.78455690891506,
            "unit": "iter/sec",
            "range": "stddev: 0.0012857887610415385",
            "extra": "mean: 72.54495059999044 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 16.753252557703576,
            "unit": "iter/sec",
            "range": "stddev: 0.0014756646771968717",
            "extra": "mean: 59.68990180000446 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 37.84765531503837,
            "unit": "iter/sec",
            "range": "stddev: 0.0010998972928223472",
            "extra": "mean: 26.42171600000438 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 20.963983850585922,
            "unit": "iter/sec",
            "range": "stddev: 0.004042433467908445",
            "extra": "mean: 47.70085720000452 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 193.57899255975283,
            "unit": "iter/sec",
            "range": "stddev: 0.00011549181685093525",
            "extra": "mean: 5.165849800005162 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 186.7992413256188,
            "unit": "iter/sec",
            "range": "stddev: 0.00011754136869249941",
            "extra": "mean: 5.353340800013484 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 6.707473639511373,
            "unit": "iter/sec",
            "range": "stddev: 0.0011859387232463355",
            "extra": "mean: 149.08742899999652 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 6.820273540274371,
            "unit": "iter/sec",
            "range": "stddev: 0.0005918636292222088",
            "extra": "mean: 146.62168520000023 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.7257069936917968,
            "unit": "iter/sec",
            "range": "stddev: 0.0071148076708248105",
            "extra": "mean: 1.3779666018000285 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.34146970323348025,
            "unit": "iter/sec",
            "range": "stddev: 0.01793721835020603",
            "extra": "mean: 2.9285174952000035 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.8899327494694315,
            "unit": "iter/sec",
            "range": "stddev: 0.006393879398142911",
            "extra": "mean: 1.1236804136000047 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.5659289915895962,
            "unit": "iter/sec",
            "range": "stddev: 0.007049035469112478",
            "extra": "mean: 1.7670061348000103 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.17241772595772292,
            "unit": "iter/sec",
            "range": "stddev: 0.027561102514112937",
            "extra": "mean: 5.799867701799997 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.18570534094806265,
            "unit": "iter/sec",
            "range": "stddev: 0.029060702767837888",
            "extra": "mean: 5.384874742399984 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.19262550643468604,
            "unit": "iter/sec",
            "range": "stddev: 0.06448335297114129",
            "extra": "mean: 5.191420484799982 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.315937267660849,
            "unit": "iter/sec",
            "range": "stddev: 0.04059778216727112",
            "extra": "mean: 301.57385960001193 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.377961284608501,
            "unit": "iter/sec",
            "range": "stddev: 0.04297992002576771",
            "extra": "mean: 296.0365486000228 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.9520494521847205,
            "unit": "iter/sec",
            "range": "stddev: 0.041666057641921654",
            "extra": "mean: 338.7477127999773 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 37.5077611059487,
            "unit": "iter/sec",
            "range": "stddev: 0.004054433825415108",
            "extra": "mean: 26.661148799985313 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 38.503884144721226,
            "unit": "iter/sec",
            "range": "stddev: 0.001737642206312842",
            "extra": "mean: 25.9714058000327 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 36.74305071704877,
            "unit": "iter/sec",
            "range": "stddev: 0.006124087980994847",
            "extra": "mean: 27.216030799968394 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 40.990506065924855,
            "unit": "iter/sec",
            "range": "stddev: 0.004044728971462525",
            "extra": "mean: 24.39589299999625 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.738738751529349,
            "unit": "iter/sec",
            "range": "stddev: 0.006809158610084986",
            "extra": "mean: 211.02661539998735 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 7.956385399408933,
            "unit": "iter/sec",
            "range": "stddev: 0.00670168968739814",
            "extra": "mean: 125.6852138000113 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.834088555414676,
            "unit": "iter/sec",
            "range": "stddev: 0.009929515215800181",
            "extra": "mean: 206.8642286000113 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.797970054580418,
            "unit": "iter/sec",
            "range": "stddev: 0.008826210586264231",
            "extra": "mean: 128.23850220001987 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.913240196537912,
            "unit": "iter/sec",
            "range": "stddev: 0.012602967161040304",
            "extra": "mean: 203.5316735999686 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 8.19619827309953,
            "unit": "iter/sec",
            "range": "stddev: 0.0025672478358604945",
            "extra": "mean: 122.00778539997827 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 47.293478636492466,
            "unit": "iter/sec",
            "range": "stddev: 0.0005617406036412822",
            "extra": "mean: 21.144564300000184 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.1438336187149045,
            "unit": "iter/sec",
            "range": "stddev: 0.005697620868551456",
            "extra": "mean: 874.2530239000132 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 3.069011315896257,
            "unit": "iter/sec",
            "range": "stddev: 0.0082756306535265",
            "extra": "mean: 325.83783409999114 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 140.71223014979282,
            "unit": "iter/sec",
            "range": "stddev: 0.001651095804106243",
            "extra": "mean: 7.106702800001585 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 113.61446315769851,
            "unit": "iter/sec",
            "range": "stddev: 0.002495063845578444",
            "extra": "mean: 8.801696299985906 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "e237b1da86a3777b48727be523d0408cc45bbce3",
          "message": "build!: move pandas into a pandas extra (#1837)",
          "timestamp": "2026-12-03T16:32:43+01:00",
          "tree_id": "7c9959b6ece317db798e8b2b1eac85abc91d0b2f",
          "url": "https://github.com/pymovements/pymovements/commit/e237b1da86a3777b48727be523d0408cc45bbce3"
        },
        "date": 1796312861627,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 27.72426909130753,
            "unit": "iter/sec",
            "range": "stddev: 0.00603979843778239",
            "extra": "mean: 36.06948109999166 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 6.925303036701134,
            "unit": "iter/sec",
            "range": "stddev: 0.020673772803496335",
            "extra": "mean: 144.39801329998545 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.5130223334126,
            "unit": "iter/sec",
            "range": "stddev: 0.010448239254913986",
            "extra": "mean: 74.00268979999964 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 2.9391183227273494,
            "unit": "iter/sec",
            "range": "stddev: 0.035843554267818836",
            "extra": "mean: 340.23808849997295 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.544421444069935,
            "unit": "iter/sec",
            "range": "stddev: 0.03623887452004231",
            "extra": "mean: 132.54826859997593 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.055550755790795,
            "unit": "iter/sec",
            "range": "stddev: 0.024958760277292148",
            "extra": "mean: 124.13800499998615 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 333.0620875679036,
            "unit": "iter/sec",
            "range": "stddev: 0.00006167585012716428",
            "extra": "mean: 3.0024432000118395 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 326.59971808195627,
            "unit": "iter/sec",
            "range": "stddev: 0.000026765916875799885",
            "extra": "mean: 3.0618519999734417 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 272.4633498651201,
            "unit": "iter/sec",
            "range": "stddev: 0.00004638102184429179",
            "extra": "mean: 3.6702183999977933 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 229.80312077163373,
            "unit": "iter/sec",
            "range": "stddev: 0.000016955523540026344",
            "extra": "mean: 4.351551000013387 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 346.74388421718504,
            "unit": "iter/sec",
            "range": "stddev: 0.00011255301451813607",
            "extra": "mean: 2.883973000007245 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 342.9098921991613,
            "unit": "iter/sec",
            "range": "stddev: 0.00004759046559013195",
            "extra": "mean: 2.9162179999730142 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 147.08164714044437,
            "unit": "iter/sec",
            "range": "stddev: 0.00013510384698484716",
            "extra": "mean: 6.798944799993478 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 149.07634828894342,
            "unit": "iter/sec",
            "range": "stddev: 0.00040318519186706685",
            "extra": "mean: 6.707972200001677 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 75.88048720055374,
            "unit": "iter/sec",
            "range": "stddev: 0.0026544264610769415",
            "extra": "mean: 13.178618600022673 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 86.04315642476062,
            "unit": "iter/sec",
            "range": "stddev: 0.00018105133493782145",
            "extra": "mean: 11.622074800038718 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 6.788166400763017,
            "unit": "iter/sec",
            "range": "stddev: 0.004790267751771685",
            "extra": "mean: 147.31518659996254 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 23.740556700988055,
            "unit": "iter/sec",
            "range": "stddev: 0.004489613341903273",
            "extra": "mean: 42.122011399942494 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 53.79073358448711,
            "unit": "iter/sec",
            "range": "stddev: 0.0022561052146085952",
            "extra": "mean: 18.590562599956684 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 41.173243768504165,
            "unit": "iter/sec",
            "range": "stddev: 0.00035044270651578665",
            "extra": "mean: 24.28761759997542 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 15.977780505932891,
            "unit": "iter/sec",
            "range": "stddev: 0.0002789858827496927",
            "extra": "mean: 62.58691559999079 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 8.413221300545045,
            "unit": "iter/sec",
            "range": "stddev: 0.0004636141430838112",
            "extra": "mean: 118.86053680000259 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 15.93972056745486,
            "unit": "iter/sec",
            "range": "stddev: 0.007018407741941256",
            "extra": "mean: 62.736356999994314 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 10.739041321660798,
            "unit": "iter/sec",
            "range": "stddev: 0.004723995542454494",
            "extra": "mean: 93.11818159997074 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 120.76070160772468,
            "unit": "iter/sec",
            "range": "stddev: 0.0005183518320189548",
            "extra": "mean: 8.280839600024592 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 111.51998550801075,
            "unit": "iter/sec",
            "range": "stddev: 0.00033227082293889624",
            "extra": "mean: 8.967002599979423 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 2.5369988697401356,
            "unit": "iter/sec",
            "range": "stddev: 0.002844095317246019",
            "extra": "mean: 394.1665137999962 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 2.558639709555574,
            "unit": "iter/sec",
            "range": "stddev: 0.010755595575277218",
            "extra": "mean: 390.83267420003267 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.36559688597762957,
            "unit": "iter/sec",
            "range": "stddev: 0.012084472012404639",
            "extra": "mean: 2.7352530570000226 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.1730131958109435,
            "unit": "iter/sec",
            "range": "stddev: 0.09657717451346384",
            "extra": "mean: 5.779905950600027 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5181521223598758,
            "unit": "iter/sec",
            "range": "stddev: 0.006864749789147894",
            "extra": "mean: 1.9299351616000195 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.3268129473427296,
            "unit": "iter/sec",
            "range": "stddev: 0.02036980643307234",
            "extra": "mean: 3.05985429320001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.10844950451504977,
            "unit": "iter/sec",
            "range": "stddev: 0.0939476023317322",
            "extra": "mean: 9.220881224600044 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.11239543931463224,
            "unit": "iter/sec",
            "range": "stddev: 0.10271995669633953",
            "extra": "mean: 8.89715815959994 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.11069387540469795,
            "unit": "iter/sec",
            "range": "stddev: 0.12569667015664476",
            "extra": "mean: 9.033923478999986 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.8633354155527977,
            "unit": "iter/sec",
            "range": "stddev: 0.05997457789813224",
            "extra": "mean: 349.24305219999496 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.833839860009879,
            "unit": "iter/sec",
            "range": "stddev: 0.06206231501703694",
            "extra": "mean: 352.8780910000023 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.5256287623016784,
            "unit": "iter/sec",
            "range": "stddev: 0.06523510456084924",
            "extra": "mean: 395.9410087999913 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 31.033231712750343,
            "unit": "iter/sec",
            "range": "stddev: 0.003990744534200697",
            "extra": "mean: 32.22352119998959 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 34.36384077225302,
            "unit": "iter/sec",
            "range": "stddev: 0.006359089311327352",
            "extra": "mean: 29.100356000003558 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 37.3531314093837,
            "unit": "iter/sec",
            "range": "stddev: 0.0031068545413562004",
            "extra": "mean: 26.771517199995287 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 36.43020189344104,
            "unit": "iter/sec",
            "range": "stddev: 0.005144867872586531",
            "extra": "mean: 27.449751800031663 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.7430368463339865,
            "unit": "iter/sec",
            "range": "stddev: 0.01710369133788582",
            "extra": "mean: 267.1627454000145 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.6044750374764485,
            "unit": "iter/sec",
            "range": "stddev: 0.010518843381880395",
            "extra": "mean: 151.41248840000117 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.8197880237665127,
            "unit": "iter/sec",
            "range": "stddev: 0.017178752211109906",
            "extra": "mean: 261.7946320000101 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.460349312791944,
            "unit": "iter/sec",
            "range": "stddev: 0.01253288959445212",
            "extra": "mean: 154.7903916000223 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.6181768768702356,
            "unit": "iter/sec",
            "range": "stddev: 0.021333722133432077",
            "extra": "mean: 276.382287000024 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 5.914807412906439,
            "unit": "iter/sec",
            "range": "stddev: 0.004129041251886717",
            "extra": "mean: 169.06721220000236 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.271672339259798,
            "unit": "iter/sec",
            "range": "stddev: 0.0022879417375200922",
            "extra": "mean: 38.06381212000815 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6335930550222928,
            "unit": "iter/sec",
            "range": "stddev: 0.010287355391679123",
            "extra": "mean: 1.5783001282500095 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.1312269981572336,
            "unit": "iter/sec",
            "range": "stddev: 0.008829849644957498",
            "extra": "mean: 469.2132751999907 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 141.99912128155492,
            "unit": "iter/sec",
            "range": "stddev: 0.0019124487147484728",
            "extra": "mean: 7.042297099974348 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 95.28934275413316,
            "unit": "iter/sec",
            "range": "stddev: 0.0033778827408277434",
            "extra": "mean: 10.49435300000141 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "5b7669c2163a5918a0b52687e0bed7b56e95969b",
          "message": "docs: add v0.29.0 migration note (#1853)",
          "timestamp": "2026-12-03T17:30:19+01:00",
          "tree_id": "c3b3a952f1a6760832d9c8817c1c666661b6c77f",
          "url": "https://github.com/pymovements/pymovements/commit/5b7669c2163a5918a0b52687e0bed7b56e95969b"
        },
        "date": 1796316310358,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.758488405760385,
            "unit": "iter/sec",
            "range": "stddev: 0.0064939011754689725",
            "extra": "mean: 34.77234220000582 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 6.862578769314007,
            "unit": "iter/sec",
            "range": "stddev: 0.019805588198613003",
            "extra": "mean: 145.71781739999778 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.64375190166377,
            "unit": "iter/sec",
            "range": "stddev: 0.006886268426807545",
            "extra": "mean: 73.29362240001274 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.176719556604566,
            "unit": "iter/sec",
            "range": "stddev: 0.03928394490973579",
            "extra": "mean: 314.79014189998225 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 8.106840058096013,
            "unit": "iter/sec",
            "range": "stddev: 0.046564064488270544",
            "extra": "mean: 123.35262480000893 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.523945547956604,
            "unit": "iter/sec",
            "range": "stddev: 0.017876028289860263",
            "extra": "mean: 117.31656360002489 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 342.92866013919684,
            "unit": "iter/sec",
            "range": "stddev: 0.000025981249271185488",
            "extra": "mean: 2.9160584000010203 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 337.9430340244971,
            "unit": "iter/sec",
            "range": "stddev: 0.00007639214125961",
            "extra": "mean: 2.959078599997156 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 285.99321898812303,
            "unit": "iter/sec",
            "range": "stddev: 0.0000829253294567069",
            "extra": "mean: 3.496586399978696 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 234.88749147525536,
            "unit": "iter/sec",
            "range": "stddev: 0.0000720713632434814",
            "extra": "mean: 4.257357400001638 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 351.4899447882567,
            "unit": "iter/sec",
            "range": "stddev: 0.00005741398604994585",
            "extra": "mean: 2.845031599986214 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 355.99986871061196,
            "unit": "iter/sec",
            "range": "stddev: 0.0000581652665916524",
            "extra": "mean: 2.8089897999734603 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 142.7382133772903,
            "unit": "iter/sec",
            "range": "stddev: 0.0005147304367995427",
            "extra": "mean: 7.005832400022882 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 151.62836736372168,
            "unit": "iter/sec",
            "range": "stddev: 0.00008782357381820376",
            "extra": "mean: 6.595071999959146 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 89.67739632806088,
            "unit": "iter/sec",
            "range": "stddev: 0.0002784606570557724",
            "extra": "mean: 11.15108199999213 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 75.72780325704723,
            "unit": "iter/sec",
            "range": "stddev: 0.0025702230496478344",
            "extra": "mean: 13.205189599989353 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 6.806948453476969,
            "unit": "iter/sec",
            "range": "stddev: 0.014022178595007607",
            "extra": "mean: 146.90870759998234 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 23.08552342884392,
            "unit": "iter/sec",
            "range": "stddev: 0.003530517953322878",
            "extra": "mean: 43.31718980001824 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 56.663103917341736,
            "unit": "iter/sec",
            "range": "stddev: 0.0024197104932964044",
            "extra": "mean: 17.64816840000094 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 42.589237207453344,
            "unit": "iter/sec",
            "range": "stddev: 0.0001276557989892539",
            "extra": "mean: 23.480110599984982 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 16.11197430297034,
            "unit": "iter/sec",
            "range": "stddev: 0.0010792502392720131",
            "extra": "mean: 62.06564020001224 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 8.500770270946855,
            "unit": "iter/sec",
            "range": "stddev: 0.00104583700980792",
            "extra": "mean: 117.6363985999842 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 13.903994729470467,
            "unit": "iter/sec",
            "range": "stddev: 0.006943479006660364",
            "extra": "mean: 71.92177640001773 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 10.481543885799512,
            "unit": "iter/sec",
            "range": "stddev: 0.0049628659675420295",
            "extra": "mean: 95.4057923999926 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 108.14248455814516,
            "unit": "iter/sec",
            "range": "stddev: 0.00016655426493786678",
            "extra": "mean: 9.24705959998846 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 110.30712172136707,
            "unit": "iter/sec",
            "range": "stddev: 0.0006076761542446265",
            "extra": "mean: 9.06559779998588 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 2.553542742965906,
            "unit": "iter/sec",
            "range": "stddev: 0.004869152120821764",
            "extra": "mean: 391.6127908000135 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 2.6155746494374124,
            "unit": "iter/sec",
            "range": "stddev: 0.0019889461513088657",
            "extra": "mean: 382.32516140003554 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.36827191178775565,
            "unit": "iter/sec",
            "range": "stddev: 0.0575787035597672",
            "extra": "mean: 2.7153849316000107 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.17288985173096016,
            "unit": "iter/sec",
            "range": "stddev: 0.013048823373654025",
            "extra": "mean: 5.7840294846000235 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5177217542954246,
            "unit": "iter/sec",
            "range": "stddev: 0.008830180496979237",
            "extra": "mean: 1.9315394643999753 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.33183568281791337,
            "unit": "iter/sec",
            "range": "stddev: 0.023975380223715693",
            "extra": "mean: 3.0135396878000167 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.10894176283479001,
            "unit": "iter/sec",
            "range": "stddev: 0.0634347699922555",
            "extra": "mean: 9.179216252600009 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.1128874851546053,
            "unit": "iter/sec",
            "range": "stddev: 0.03970155611531398",
            "extra": "mean: 8.858377867399986 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.1113928882070164,
            "unit": "iter/sec",
            "range": "stddev: 0.07792333364409142",
            "extra": "mean: 8.977233790200012 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.996572130643249,
            "unit": "iter/sec",
            "range": "stddev: 0.06157142501568781",
            "extra": "mean: 333.7146434000033 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.001426664534695,
            "unit": "iter/sec",
            "range": "stddev: 0.06181219674027824",
            "extra": "mean: 333.1748904000051 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.5710694093398407,
            "unit": "iter/sec",
            "range": "stddev: 0.06635332125559813",
            "extra": "mean: 388.943214200026 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 36.63037582999462,
            "unit": "iter/sec",
            "range": "stddev: 0.005199326777620275",
            "extra": "mean: 27.299747200004276 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 35.514576343431116,
            "unit": "iter/sec",
            "range": "stddev: 0.005497245976708132",
            "extra": "mean: 28.157452600021315 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 37.385637335382285,
            "unit": "iter/sec",
            "range": "stddev: 0.00485675599653004",
            "extra": "mean: 26.748240000006263 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 38.20677334568854,
            "unit": "iter/sec",
            "range": "stddev: 0.002759229398249095",
            "extra": "mean: 26.173369599996477 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.8739366019816908,
            "unit": "iter/sec",
            "range": "stddev: 0.018924636134821694",
            "extra": "mean: 258.13535499999034 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 5.97048360794262,
            "unit": "iter/sec",
            "range": "stddev: 0.021039621437825395",
            "extra": "mean: 167.4906197999917 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.5561681268523473,
            "unit": "iter/sec",
            "range": "stddev: 0.03653970287795923",
            "extra": "mean: 281.20155300000533 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.485290178310756,
            "unit": "iter/sec",
            "range": "stddev: 0.007514328874482285",
            "extra": "mean: 154.19510499998523 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.7802488996013905,
            "unit": "iter/sec",
            "range": "stddev: 0.016211089598217668",
            "extra": "mean: 264.5328460000201 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.568920412723838,
            "unit": "iter/sec",
            "range": "stddev: 0.009590469598697195",
            "extra": "mean: 152.23201639998933 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.948659218934576,
            "unit": "iter/sec",
            "range": "stddev: 0.0013096023412094311",
            "extra": "mean: 37.10759752000513 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6350120968620133,
            "unit": "iter/sec",
            "range": "stddev: 0.004785172652919848",
            "extra": "mean: 1.5747731499000053 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.278038045219224,
            "unit": "iter/sec",
            "range": "stddev: 0.009012272832972719",
            "extra": "mean: 438.97423139997045 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 138.39346718665558,
            "unit": "iter/sec",
            "range": "stddev: 0.0018336767493696",
            "extra": "mean: 7.225774599976376 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 101.00416625000021,
            "unit": "iter/sec",
            "range": "stddev: 0.0028285321359476545",
            "extra": "mean: 9.900581700014754 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "8ac79fc4d54191a92b7bb826ae59da0ab0033433",
          "message": "chore!: remove the deprecated keyword passthrough from from_csv and from_ipc (#1896)",
          "timestamp": "2026-12-03T18:35:41+01:00",
          "tree_id": "7208454d549a76b9813fb649b320870b2b4bf480",
          "url": "https://github.com/pymovements/pymovements/commit/8ac79fc4d54191a92b7bb826ae59da0ab0033433"
        },
        "date": 1796320133349,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 26.324855338199953,
            "unit": "iter/sec",
            "range": "stddev: 0.005246404486507258",
            "extra": "mean: 37.98691340001028 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 6.442125995736749,
            "unit": "iter/sec",
            "range": "stddev: 0.01713192983042001",
            "extra": "mean: 155.22825859999898 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 12.14372442250164,
            "unit": "iter/sec",
            "range": "stddev: 0.006527106932754574",
            "extra": "mean: 82.34705969999254 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 2.7917396617718215,
            "unit": "iter/sec",
            "range": "stddev: 0.03083673516118101",
            "extra": "mean: 358.1995891999952 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.2241867378648585,
            "unit": "iter/sec",
            "range": "stddev: 0.0352688721294544",
            "extra": "mean: 138.42388579998897 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 6.744446819762539,
            "unit": "iter/sec",
            "range": "stddev: 0.020869797978556988",
            "extra": "mean: 148.270129000025 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 341.07787019269415,
            "unit": "iter/sec",
            "range": "stddev: 0.00013685865303638713",
            "extra": "mean: 2.931881799997882 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 309.23062061119043,
            "unit": "iter/sec",
            "range": "stddev: 0.0008292359419437476",
            "extra": "mean: 3.2338323999852037 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 260.531042509442,
            "unit": "iter/sec",
            "range": "stddev: 0.00017701411227700345",
            "extra": "mean: 3.838314199981596 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 246.04755361119547,
            "unit": "iter/sec",
            "range": "stddev: 0.00007698600176969783",
            "extra": "mean: 4.06425499999159 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 347.8734703484519,
            "unit": "iter/sec",
            "range": "stddev: 0.00016390668293186396",
            "extra": "mean: 2.874608399997669 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 362.8365399583249,
            "unit": "iter/sec",
            "range": "stddev: 0.0001727436949329125",
            "extra": "mean: 2.7560620000258496 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 146.4938184149221,
            "unit": "iter/sec",
            "range": "stddev: 0.00034736560141698255",
            "extra": "mean: 6.826226600003338 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 152.70153135802434,
            "unit": "iter/sec",
            "range": "stddev: 0.00019960991152698552",
            "extra": "mean: 6.54872280000518 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 88.20125621524609,
            "unit": "iter/sec",
            "range": "stddev: 0.0011108858122950063",
            "extra": "mean: 11.33770699999559 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 87.21241053527419,
            "unit": "iter/sec",
            "range": "stddev: 0.00041841043979882483",
            "extra": "mean: 11.466258000007201 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 7.008697466951005,
            "unit": "iter/sec",
            "range": "stddev: 0.003471685948390458",
            "extra": "mean: 142.67986380000366 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 5.4425131188349765,
            "unit": "iter/sec",
            "range": "stddev: 0.002916942690352081",
            "extra": "mean: 183.7386476000006 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 78.75144684132943,
            "unit": "iter/sec",
            "range": "stddev: 0.0005809668585069766",
            "extra": "mean: 12.698179399990295 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 42.2667838482419,
            "unit": "iter/sec",
            "range": "stddev: 0.0003688956308383194",
            "extra": "mean: 23.659240399990722 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 10.283839587594333,
            "unit": "iter/sec",
            "range": "stddev: 0.001494271834791861",
            "extra": "mean: 97.23994539999694 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 12.3624466413337,
            "unit": "iter/sec",
            "range": "stddev: 0.0024705740513431655",
            "extra": "mean: 80.89013679998516 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 27.849737631795286,
            "unit": "iter/sec",
            "range": "stddev: 0.0018114445285387234",
            "extra": "mean: 35.90698100000509 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 18.35507257959067,
            "unit": "iter/sec",
            "range": "stddev: 0.00266843410578839",
            "extra": "mean: 54.48085240000182 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 134.1613593552043,
            "unit": "iter/sec",
            "range": "stddev: 0.00032598541101393983",
            "extra": "mean: 7.453710999993746 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 128.52843324010917,
            "unit": "iter/sec",
            "range": "stddev: 0.00037187831811715693",
            "extra": "mean: 7.780379599989828 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 4.981774526618716,
            "unit": "iter/sec",
            "range": "stddev: 0.007857236924021642",
            "extra": "mean: 200.73168599999462 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 5.063845188003272,
            "unit": "iter/sec",
            "range": "stddev: 0.004035718799442502",
            "extra": "mean: 197.4783910000042 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.4732515104831425,
            "unit": "iter/sec",
            "range": "stddev: 0.012639618856251653",
            "extra": "mean: 2.1130413275999897 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.23201310215741094,
            "unit": "iter/sec",
            "range": "stddev: 0.037896933970065286",
            "extra": "mean: 4.310101415399993 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6751213906134729,
            "unit": "iter/sec",
            "range": "stddev: 0.007047896482235671",
            "extra": "mean: 1.481215102799979 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.418739005761917,
            "unit": "iter/sec",
            "range": "stddev: 0.025004354301755224",
            "extra": "mean: 2.3881224014000053 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11693001634306804,
            "unit": "iter/sec",
            "range": "stddev: 0.13224820045438185",
            "extra": "mean: 8.552124007800012 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.12002889801345046,
            "unit": "iter/sec",
            "range": "stddev: 0.09286349366375644",
            "extra": "mean: 8.331327010000042 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.1195584063833305,
            "unit": "iter/sec",
            "range": "stddev: 0.1268804468736639",
            "extra": "mean: 8.364112823600044 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.4370872197535856,
            "unit": "iter/sec",
            "range": "stddev: 0.04299519750964458",
            "extra": "mean: 410.32589719998214 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.638817295429973,
            "unit": "iter/sec",
            "range": "stddev: 0.052051829116970844",
            "extra": "mean: 378.9576496000109 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.2350134825178225,
            "unit": "iter/sec",
            "range": "stddev: 0.0562306346224678",
            "extra": "mean: 447.4245939999719 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 32.49012238545301,
            "unit": "iter/sec",
            "range": "stddev: 0.0023732409839028914",
            "extra": "mean: 30.77858520002792 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 34.027956443442235,
            "unit": "iter/sec",
            "range": "stddev: 0.002251428312698044",
            "extra": "mean: 29.38760080000975 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 32.70628880049152,
            "unit": "iter/sec",
            "range": "stddev: 0.005365343635876588",
            "extra": "mean: 30.575159600039115 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 35.552300039365804,
            "unit": "iter/sec",
            "range": "stddev: 0.003260783614870391",
            "extra": "mean: 28.127575399980742 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.8663531232650366,
            "unit": "iter/sec",
            "range": "stddev: 0.015938100886218484",
            "extra": "mean: 258.6416626000073 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.230902804742126,
            "unit": "iter/sec",
            "range": "stddev: 0.010797946003499039",
            "extra": "mean: 160.49038659998587 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.930734533122712,
            "unit": "iter/sec",
            "range": "stddev: 0.012194854801561784",
            "extra": "mean: 254.40537680003672 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.271380161909604,
            "unit": "iter/sec",
            "range": "stddev: 0.008898962702209058",
            "extra": "mean: 159.45453380002164 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.9086710613920324,
            "unit": "iter/sec",
            "range": "stddev: 0.0131506708947232",
            "extra": "mean: 255.84143159999257 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.2070890742219165,
            "unit": "iter/sec",
            "range": "stddev: 0.010680687659350088",
            "extra": "mean: 161.10611400004018 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 34.19674099394787,
            "unit": "iter/sec",
            "range": "stddev: 0.000871677438074405",
            "extra": "mean: 29.242552680004792 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.8320074124512099,
            "unit": "iter/sec",
            "range": "stddev: 0.0038696549768073726",
            "extra": "mean: 1.2019123688500088 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.309824850464995,
            "unit": "iter/sec",
            "range": "stddev: 0.0057329620109352305",
            "extra": "mean: 432.93325889999323 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 130.43014099701796,
            "unit": "iter/sec",
            "range": "stddev: 0.0015931249966946305",
            "extra": "mean: 7.666939499995351 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 97.02254497342776,
            "unit": "iter/sec",
            "range": "stddev: 0.002875820971160981",
            "extra": "mean: 10.306882800011863 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "66853113+pre-commit-ci[bot]@users.noreply.github.com",
            "name": "pre-commit-ci[bot]",
            "username": "pre-commit-ci[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "75339c98ee2aea394f54bd3fa30fd0fbd26946a2",
          "message": "ci: pre-commit autoupdate (#1908)\n\nupdates:\n- [github.com/PyCQA/pylint: v4.1.5 → v4.2.0b1](https://github.com/PyCQA/pylint/compare/v4.1.5...v4.2.0b1)",
          "timestamp": "2026-12-09T11:34:32+01:00",
          "tree_id": "8cffa9bcc95296c5ef3b87af6d80a9771d9d2993",
          "url": "https://github.com/pymovements/pymovements/commit/75339c98ee2aea394f54bd3fa30fd0fbd26946a2"
        },
        "date": 1796813131630,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 35.91041802918774,
            "unit": "iter/sec",
            "range": "stddev: 0.004740033453110353",
            "extra": "mean: 27.847072100001924 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 8.696990829867069,
            "unit": "iter/sec",
            "range": "stddev: 0.01502798846009903",
            "extra": "mean: 114.98229899999615 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 16.870026883722172,
            "unit": "iter/sec",
            "range": "stddev: 0.005948489372073821",
            "extra": "mean: 59.276728299994375 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.920247125980964,
            "unit": "iter/sec",
            "range": "stddev: 0.028154577056851825",
            "extra": "mean: 255.0859596000009 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.463702305769832,
            "unit": "iter/sec",
            "range": "stddev: 0.03183401305777135",
            "extra": "mean: 105.66689099997575 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.767363037391156,
            "unit": "iter/sec",
            "range": "stddev: 0.023440076782183728",
            "extra": "mean: 102.3817785999995 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 465.4384057414174,
            "unit": "iter/sec",
            "range": "stddev: 0.00011004595050618444",
            "extra": "mean: 2.1485120000079405 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 458.55358808455384,
            "unit": "iter/sec",
            "range": "stddev: 0.00006153691174997169",
            "extra": "mean: 2.1807702000046447 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 360.43091389993856,
            "unit": "iter/sec",
            "range": "stddev: 0.00031469488667797135",
            "extra": "mean: 2.77445680000028 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 311.2741053000299,
            "unit": "iter/sec",
            "range": "stddev: 0.00003733858287135881",
            "extra": "mean: 3.2126026000014463 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 499.24035587170135,
            "unit": "iter/sec",
            "range": "stddev: 0.000035281955423373666",
            "extra": "mean: 2.003043200011234 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 493.2999020703377,
            "unit": "iter/sec",
            "range": "stddev: 0.0000585244652908145",
            "extra": "mean: 2.0271643999990374 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 115.96108021446507,
            "unit": "iter/sec",
            "range": "stddev: 0.005426140979012853",
            "extra": "mean: 8.623583000007784 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 185.7319042427143,
            "unit": "iter/sec",
            "range": "stddev: 0.0007861328047845816",
            "extra": "mean: 5.384104600000228 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 122.19321273886392,
            "unit": "iter/sec",
            "range": "stddev: 0.00009040632547207887",
            "extra": "mean: 8.183760600002188 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 114.77782651231928,
            "unit": "iter/sec",
            "range": "stddev: 0.0002935916589982927",
            "extra": "mean: 8.712484200009385 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 9.715044153903737,
            "unit": "iter/sec",
            "range": "stddev: 0.0018809256436786766",
            "extra": "mean: 102.93314000000464 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 7.523705208854996,
            "unit": "iter/sec",
            "range": "stddev: 0.00043650494810062047",
            "extra": "mean: 132.91323519999878 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 96.19930957761729,
            "unit": "iter/sec",
            "range": "stddev: 0.0015634447318446357",
            "extra": "mean: 10.395084999993287 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 58.47860608150801,
            "unit": "iter/sec",
            "range": "stddev: 0.00013522514465024168",
            "extra": "mean: 17.100270799994632 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 12.113994383103668,
            "unit": "iter/sec",
            "range": "stddev: 0.0008461002019184222",
            "extra": "mean: 82.5491550000038 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 14.633079768404368,
            "unit": "iter/sec",
            "range": "stddev: 0.0009107868577089007",
            "extra": "mean: 68.33831399998189 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 29.700573078491814,
            "unit": "iter/sec",
            "range": "stddev: 0.0004640779608299603",
            "extra": "mean: 33.66938400000663 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 19.353553758569934,
            "unit": "iter/sec",
            "range": "stddev: 0.0002622524576283701",
            "extra": "mean: 51.670096999998805 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 151.3330794772019,
            "unit": "iter/sec",
            "range": "stddev: 0.0016891309836492732",
            "extra": "mean: 6.607940599997164 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 184.80576526026928,
            "unit": "iter/sec",
            "range": "stddev: 0.000023088723159343432",
            "extra": "mean: 5.4110865999859925 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 5.128291578052199,
            "unit": "iter/sec",
            "range": "stddev: 0.0023438481240413175",
            "extra": "mean: 194.99671279997983 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 5.238587754649733,
            "unit": "iter/sec",
            "range": "stddev: 0.0026380534308367625",
            "extra": "mean: 190.891142199996 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.5570238779247465,
            "unit": "iter/sec",
            "range": "stddev: 0.013329255218545825",
            "extra": "mean: 1.795255176000012 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.2675704692229372,
            "unit": "iter/sec",
            "range": "stddev: 0.016988286797513553",
            "extra": "mean: 3.737333207600011 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6504706536289748,
            "unit": "iter/sec",
            "range": "stddev: 0.01427563435735052",
            "extra": "mean: 1.5373483714000031 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.4120084685697277,
            "unit": "iter/sec",
            "range": "stddev: 0.0325756968721614",
            "extra": "mean: 2.4271345767999946 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.1513693274699718,
            "unit": "iter/sec",
            "range": "stddev: 0.03394398803383731",
            "extra": "mean: 6.606358214800002 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.1560701312465445,
            "unit": "iter/sec",
            "range": "stddev: 0.03114406110139605",
            "extra": "mean: 6.407375915000012 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.15466835023701975,
            "unit": "iter/sec",
            "range": "stddev: 0.03895459574712151",
            "extra": "mean: 6.465446864000046 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.5789396127456286,
            "unit": "iter/sec",
            "range": "stddev: 0.045614775310694376",
            "extra": "mean: 279.41237020002063 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.5323936809606535,
            "unit": "iter/sec",
            "range": "stddev: 0.051350895237526235",
            "extra": "mean: 283.09415379999336 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.10907514223638,
            "unit": "iter/sec",
            "range": "stddev: 0.05118694973525135",
            "extra": "mean: 321.63905799995973 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 38.76844137222696,
            "unit": "iter/sec",
            "range": "stddev: 0.004548074930649653",
            "extra": "mean: 25.794175999976687 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 45.59462291301669,
            "unit": "iter/sec",
            "range": "stddev: 0.00414628765659559",
            "extra": "mean: 21.932410800013713 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 44.14901649329026,
            "unit": "iter/sec",
            "range": "stddev: 0.006629153422590565",
            "extra": "mean: 22.650561199975527 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 52.81895279244904,
            "unit": "iter/sec",
            "range": "stddev: 0.003918664368243758",
            "extra": "mean: 18.93259799999214 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.830205440095073,
            "unit": "iter/sec",
            "range": "stddev: 0.014250423117371382",
            "extra": "mean: 207.03053159998035 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 7.774304030424609,
            "unit": "iter/sec",
            "range": "stddev: 0.014364188494063674",
            "extra": "mean: 128.62887740002407 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.663114239711711,
            "unit": "iter/sec",
            "range": "stddev: 0.014626918323637168",
            "extra": "mean: 214.44896020000215 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.537408156682715,
            "unit": "iter/sec",
            "range": "stddev: 0.01120306404550456",
            "extra": "mean: 132.67159999998057 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.882128053300239,
            "unit": "iter/sec",
            "range": "stddev: 0.00867902914972916",
            "extra": "mean: 204.82871179997346 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 8.002168523650855,
            "unit": "iter/sec",
            "range": "stddev: 0.002990700247963057",
            "extra": "mean: 124.96612600002663 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 37.847373612514154,
            "unit": "iter/sec",
            "range": "stddev: 0.0002738464572654124",
            "extra": "mean: 26.421912659993723 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.9140840505876863,
            "unit": "iter/sec",
            "range": "stddev: 0.007744756620835598",
            "extra": "mean: 1.0939913013000022 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.8526263801889646,
            "unit": "iter/sec",
            "range": "stddev: 0.010146369728687665",
            "extra": "mean: 350.55414439999595 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 177.23952104589895,
            "unit": "iter/sec",
            "range": "stddev: 0.001394505872201882",
            "extra": "mean: 5.6420824999918295 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 121.85478482425142,
            "unit": "iter/sec",
            "range": "stddev: 0.0029432356067763754",
            "extra": "mean: 8.206489400004102 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49326130+cbueth@users.noreply.github.com",
            "name": "Carlson Büth",
            "username": "cbueth"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "54ec56c5769b4a34497b1307fd20ba6af29ffcf9",
          "message": "dataset: download ETDD70 from the working Zenodo file endpoint (#1907)",
          "timestamp": "2026-12-09T11:58:30+01:00",
          "tree_id": "db3e5ae18e54a68e8c7584cf0a53ade983a1f0b9",
          "url": "https://github.com/pymovements/pymovements/commit/54ec56c5769b4a34497b1307fd20ba6af29ffcf9"
        },
        "date": 1796814775788,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.384754610743684,
            "unit": "iter/sec",
            "range": "stddev: 0.006434653926458168",
            "extra": "mean: 35.23017950000167 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.041034053696384,
            "unit": "iter/sec",
            "range": "stddev: 0.019371953075337334",
            "extra": "mean: 142.02459360000148 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.655560722940937,
            "unit": "iter/sec",
            "range": "stddev: 0.008151026496336118",
            "extra": "mean: 73.23024080000096 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.1885000394584573,
            "unit": "iter/sec",
            "range": "stddev: 0.038091322704293606",
            "extra": "mean: 313.62709350000273 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.597908218063299,
            "unit": "iter/sec",
            "range": "stddev: 0.03537230160738517",
            "extra": "mean: 131.61517240002922 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 7.8265060461837415,
            "unit": "iter/sec",
            "range": "stddev: 0.01844717176680319",
            "extra": "mean: 127.77093560000594 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 350.8172709317691,
            "unit": "iter/sec",
            "range": "stddev: 0.00009982355724874957",
            "extra": "mean: 2.8504867999913586 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 329.0081050489679,
            "unit": "iter/sec",
            "range": "stddev: 0.00007336918850180098",
            "extra": "mean: 3.0394387999990613 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 285.5346599382685,
            "unit": "iter/sec",
            "range": "stddev: 0.00007106392159383905",
            "extra": "mean: 3.5022018000063326 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 238.13622020563753,
            "unit": "iter/sec",
            "range": "stddev: 0.00006212782707166813",
            "extra": "mean: 4.199277199984408 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 359.4021101515948,
            "unit": "iter/sec",
            "range": "stddev: 0.00005344719919351117",
            "extra": "mean: 2.782398799990915 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 356.7251829150762,
            "unit": "iter/sec",
            "range": "stddev: 0.00006407228270022107",
            "extra": "mean: 2.803278399994724 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 152.47956628938988,
            "unit": "iter/sec",
            "range": "stddev: 0.00002309982105533826",
            "extra": "mean: 6.558255800007373 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 152.68216608510437,
            "unit": "iter/sec",
            "range": "stddev: 0.00017365615047966216",
            "extra": "mean: 6.549553399986507 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 91.12388979890213,
            "unit": "iter/sec",
            "range": "stddev: 0.00010226651101044778",
            "extra": "mean: 10.974070600002506 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 88.14401010680244,
            "unit": "iter/sec",
            "range": "stddev: 0.00016838795205386425",
            "extra": "mean: 11.345070400000168 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 7.064442906446379,
            "unit": "iter/sec",
            "range": "stddev: 0.005033790889765893",
            "extra": "mean: 141.5539785999954 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 24.387958096453893,
            "unit": "iter/sec",
            "range": "stddev: 0.0016012037791824619",
            "extra": "mean: 41.00384280000071 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 54.47995834334992,
            "unit": "iter/sec",
            "range": "stddev: 0.0031519027791397157",
            "extra": "mean: 18.355373799988683 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 42.84860802653085,
            "unit": "iter/sec",
            "range": "stddev: 0.00016863269511968812",
            "extra": "mean: 23.337981000008767 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 16.10737189568644,
            "unit": "iter/sec",
            "range": "stddev: 0.0006375937564077298",
            "extra": "mean: 62.08337440000378 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 8.37722046040113,
            "unit": "iter/sec",
            "range": "stddev: 0.0030870503047745355",
            "extra": "mean: 119.37133619999258 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 16.577650485732246,
            "unit": "iter/sec",
            "range": "stddev: 0.0028006918046974082",
            "extra": "mean: 60.32217900001342 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 10.858079116420182,
            "unit": "iter/sec",
            "range": "stddev: 0.0017682406951552267",
            "extra": "mean: 92.09732120000353 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 125.33546978471249,
            "unit": "iter/sec",
            "range": "stddev: 0.0001224726271375288",
            "extra": "mean: 7.978587400020841 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 112.63024787134272,
            "unit": "iter/sec",
            "range": "stddev: 0.0003272184011666199",
            "extra": "mean: 8.87860959999216 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 2.6272669261671395,
            "unit": "iter/sec",
            "range": "stddev: 0.0025692461751932565",
            "extra": "mean: 380.62367779998567 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 2.665706850125741,
            "unit": "iter/sec",
            "range": "stddev: 0.0041152371722727515",
            "extra": "mean: 375.1350227999865 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.3772121674325675,
            "unit": "iter/sec",
            "range": "stddev: 0.023469115151534797",
            "extra": "mean: 2.6510279527999727 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.1770135801245839,
            "unit": "iter/sec",
            "range": "stddev: 0.013733943059635994",
            "extra": "mean: 5.64928407919997 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.532014326019206,
            "unit": "iter/sec",
            "range": "stddev: 0.00823963877379931",
            "extra": "mean: 1.8796486318000007 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.34118628047571975,
            "unit": "iter/sec",
            "range": "stddev: 0.013492281688565923",
            "extra": "mean: 2.930950208799982 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11111458280723595,
            "unit": "iter/sec",
            "range": "stddev: 0.0515719863817834",
            "extra": "mean: 8.999718801400013 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.11520032784015281,
            "unit": "iter/sec",
            "range": "stddev: 0.041052613121806025",
            "extra": "mean: 8.68053085219999 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.11378220597264328,
            "unit": "iter/sec",
            "range": "stddev: 0.045690853018854574",
            "extra": "mean: 8.788720445800028 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.969257812399501,
            "unit": "iter/sec",
            "range": "stddev: 0.07383112820637679",
            "extra": "mean: 336.7844974000036 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.003988242586991,
            "unit": "iter/sec",
            "range": "stddev: 0.05444844891162969",
            "extra": "mean: 332.89078360000985 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.6520466688818334,
            "unit": "iter/sec",
            "range": "stddev: 0.07154884295008938",
            "extra": "mean: 377.06727100003263 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 36.70132000406504,
            "unit": "iter/sec",
            "range": "stddev: 0.0040248382705071984",
            "extra": "mean: 27.24697640001068 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 37.614002682148936,
            "unit": "iter/sec",
            "range": "stddev: 0.005415442367232831",
            "extra": "mean: 26.58584379998956 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 34.306123959456755,
            "unit": "iter/sec",
            "range": "stddev: 0.00488556754158419",
            "extra": "mean: 29.149314599976606 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 37.926993662408655,
            "unit": "iter/sec",
            "range": "stddev: 0.0036326266919281436",
            "extra": "mean: 26.36644519998299 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.6646293059874124,
            "unit": "iter/sec",
            "range": "stddev: 0.023862111016664772",
            "extra": "mean: 272.8788961999953 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.691735585564859,
            "unit": "iter/sec",
            "range": "stddev: 0.00973576626717369",
            "extra": "mean: 149.43806240000868 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.925467891690153,
            "unit": "iter/sec",
            "range": "stddev: 0.02071626808473667",
            "extra": "mean: 254.7467021999864 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.815770757864891,
            "unit": "iter/sec",
            "range": "stddev: 0.01060390383862027",
            "extra": "mean: 146.71854959999564 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.8029281182017285,
            "unit": "iter/sec",
            "range": "stddev: 0.009704550614775199",
            "extra": "mean: 262.95527260001563 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.842850009421661,
            "unit": "iter/sec",
            "range": "stddev: 0.006324410124857084",
            "extra": "mean: 146.13793939997777 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 27.49059800929694,
            "unit": "iter/sec",
            "range": "stddev: 0.0011938286664291975",
            "extra": "mean: 36.37607300000582 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6498232032103037,
            "unit": "iter/sec",
            "range": "stddev: 0.00934207217474387",
            "extra": "mean: 1.5388801062500193 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.2670321530562902,
            "unit": "iter/sec",
            "range": "stddev: 0.004412770816878942",
            "extra": "mean: 441.1053450000054 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 141.90276567105266,
            "unit": "iter/sec",
            "range": "stddev: 0.0017723459644339334",
            "extra": "mean: 7.047078999983114 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 101.24430567835066,
            "unit": "iter/sec",
            "range": "stddev: 0.002608696570272692",
            "extra": "mean: 9.87709870001936 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49326130+cbueth@users.noreply.github.com",
            "name": "Carlson Büth",
            "username": "cbueth"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "fb154b90e6b075967d904051f627e745faf964ce",
          "message": "test: resolve named sources in dataset download integration test (#1906)",
          "timestamp": "2026-12-09T11:20:29Z",
          "tree_id": "16d74348cbf1c457955d7bb3bd96dc72ee25bbe2",
          "url": "https://github.com/pymovements/pymovements/commit/fb154b90e6b075967d904051f627e745faf964ce"
        },
        "date": 1796815713855,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 43.99487528337273,
            "unit": "iter/sec",
            "range": "stddev: 0.0037119426452753975",
            "extra": "mean: 22.72992009998802 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 10.720423524309615,
            "unit": "iter/sec",
            "range": "stddev: 0.013944803314451658",
            "extra": "mean: 93.27989680000996 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 17.77581924591594,
            "unit": "iter/sec",
            "range": "stddev: 0.010614728738789506",
            "extra": "mean: 56.256197599992674 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 4.372108930126831,
            "unit": "iter/sec",
            "range": "stddev: 0.029357182593083352",
            "extra": "mean: 228.7225721000027 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.991154091936375,
            "unit": "iter/sec",
            "range": "stddev: 0.036548635278977504",
            "extra": "mean: 100.08853740000632 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 10.433343975762599,
            "unit": "iter/sec",
            "range": "stddev: 0.01611789182294083",
            "extra": "mean: 95.84654759999012 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 656.6601293959479,
            "unit": "iter/sec",
            "range": "stddev: 0.00012631544665772385",
            "extra": "mean: 1.5228578000005655 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 613.2040993475852,
            "unit": "iter/sec",
            "range": "stddev: 0.00008955176625941755",
            "extra": "mean: 1.6307783999877756 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 502.08364713652054,
            "unit": "iter/sec",
            "range": "stddev: 0.0001094635961236003",
            "extra": "mean: 1.9916999999963991 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 429.6621566465884,
            "unit": "iter/sec",
            "range": "stddev: 0.00006699457579059599",
            "extra": "mean: 2.3274099999980535 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 642.8596867466323,
            "unit": "iter/sec",
            "range": "stddev: 0.00025729778630580283",
            "extra": "mean: 1.5555493999954706 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 656.4839011120441,
            "unit": "iter/sec",
            "range": "stddev: 0.000054653284171592047",
            "extra": "mean: 1.5232665999974415 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 250.80359981503824,
            "unit": "iter/sec",
            "range": "stddev: 0.0007406393856479407",
            "extra": "mean: 3.9871835999861105 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 289.94795666049754,
            "unit": "iter/sec",
            "range": "stddev: 0.00009471223811325996",
            "extra": "mean: 3.4488948000102937 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 153.19625291748787,
            "unit": "iter/sec",
            "range": "stddev: 0.00023453574053753151",
            "extra": "mean: 6.527574800009006 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 133.51712767076197,
            "unit": "iter/sec",
            "range": "stddev: 0.0010216983487296002",
            "extra": "mean: 7.489675799990891 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 12.054503666844196,
            "unit": "iter/sec",
            "range": "stddev: 0.013434027862473233",
            "extra": "mean: 82.95654699998067 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 10.142085115456588,
            "unit": "iter/sec",
            "range": "stddev: 0.0016923035163120444",
            "extra": "mean: 98.59905420000814 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 107.81655582314745,
            "unit": "iter/sec",
            "range": "stddev: 0.001412448994837414",
            "extra": "mean: 9.27501339998571 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 76.16268507963369,
            "unit": "iter/sec",
            "range": "stddev: 0.00013796957645174421",
            "extra": "mean: 13.129789199979314 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 17.531848856288445,
            "unit": "iter/sec",
            "range": "stddev: 0.0011170392275282894",
            "extra": "mean: 57.03904980000516 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 21.406371461755622,
            "unit": "iter/sec",
            "range": "stddev: 0.0007755466727003198",
            "extra": "mean: 46.71506340000633 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 44.018206176592074,
            "unit": "iter/sec",
            "range": "stddev: 0.0033111321915486325",
            "extra": "mean: 22.717872599992006 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 29.310653640592413,
            "unit": "iter/sec",
            "range": "stddev: 0.0016239531197083023",
            "extra": "mean: 34.117287599997326 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 264.65048166727365,
            "unit": "iter/sec",
            "range": "stddev: 0.0001210938935485955",
            "extra": "mean: 3.778568599989285 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 260.8093885538191,
            "unit": "iter/sec",
            "range": "stddev: 0.000027718643606602317",
            "extra": "mean: 3.834217799999351 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 8.556097345512432,
            "unit": "iter/sec",
            "range": "stddev: 0.0011964446584293502",
            "extra": "mean: 116.87571559999697 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 8.768028728607549,
            "unit": "iter/sec",
            "range": "stddev: 0.00300529142074064",
            "extra": "mean: 114.05072119999886 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.8094718628773563,
            "unit": "iter/sec",
            "range": "stddev: 0.07993995724390784",
            "extra": "mean: 1.2353733908000095 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.40943372113040094,
            "unit": "iter/sec",
            "range": "stddev: 0.04224475085948348",
            "extra": "mean: 2.4423977518000015 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.8897218111759879,
            "unit": "iter/sec",
            "range": "stddev: 0.03228174133615884",
            "extra": "mean: 1.1239468195999962 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.5659567491254481,
            "unit": "iter/sec",
            "range": "stddev: 0.049570034217865246",
            "extra": "mean: 1.7669194714000014 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.22281463769102852,
            "unit": "iter/sec",
            "range": "stddev: 0.052393975478424504",
            "extra": "mean: 4.488035482600003 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.2321937154188276,
            "unit": "iter/sec",
            "range": "stddev: 0.04616623109281141",
            "extra": "mean: 4.306748777400003 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.22724488565283887,
            "unit": "iter/sec",
            "range": "stddev: 0.06611254668739772",
            "extra": "mean: 4.400539079800001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 4.063563003446459,
            "unit": "iter/sec",
            "range": "stddev: 0.040747261725532245",
            "extra": "mean: 246.0894537999934 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 4.306466883857139,
            "unit": "iter/sec",
            "range": "stddev: 0.04305119431665982",
            "extra": "mean: 232.20891439999605 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.8910527699145154,
            "unit": "iter/sec",
            "range": "stddev: 0.04130925740129035",
            "extra": "mean: 256.9998555999973 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 56.12873660082873,
            "unit": "iter/sec",
            "range": "stddev: 0.004005539692941539",
            "extra": "mean: 17.81618580000668 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 59.22057269634564,
            "unit": "iter/sec",
            "range": "stddev: 0.0034133556236893422",
            "extra": "mean: 16.88602379999793 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 62.0523104203055,
            "unit": "iter/sec",
            "range": "stddev: 0.004367938652772215",
            "extra": "mean: 16.11543540001321 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 61.22821871939323,
            "unit": "iter/sec",
            "range": "stddev: 0.003744203564703619",
            "extra": "mean: 16.332338600000185 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 5.758853010443446,
            "unit": "iter/sec",
            "range": "stddev: 0.011464047232934553",
            "extra": "mean: 173.6456892000092 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 8.077381299930439,
            "unit": "iter/sec",
            "range": "stddev: 0.040878187338149984",
            "extra": "mean: 123.80250019998584 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 6.00544051352899,
            "unit": "iter/sec",
            "range": "stddev: 0.008720200615742607",
            "extra": "mean: 166.515678199994 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 10.012565168532268,
            "unit": "iter/sec",
            "range": "stddev: 0.007923107321594774",
            "extra": "mean: 99.8745060000033 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 6.064449046835313,
            "unit": "iter/sec",
            "range": "stddev: 0.013339220345745934",
            "extra": "mean: 164.89544100001012 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 9.269206439489457,
            "unit": "iter/sec",
            "range": "stddev: 0.008759477135113665",
            "extra": "mean: 107.88410059999478 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 52.53546995033087,
            "unit": "iter/sec",
            "range": "stddev: 0.0007334325527910967",
            "extra": "mean: 19.034758820001798 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.254574016986143,
            "unit": "iter/sec",
            "range": "stddev: 0.012372641642490894",
            "extra": "mean: 797.0833019500077 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 3.4859021708215825,
            "unit": "iter/sec",
            "range": "stddev: 0.009297714137633454",
            "extra": "mean: 286.86978320000094 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 224.23833413510604,
            "unit": "iter/sec",
            "range": "stddev: 0.0013102166389191109",
            "extra": "mean: 4.45954080000206 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 171.9485004614401,
            "unit": "iter/sec",
            "range": "stddev: 0.00174020274465341",
            "extra": "mean: 5.815694799991888 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "71385469+kirthan98@users.noreply.github.com",
            "name": "kirthan98",
            "username": "kirthan98"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "6e9f8e61aae6242b11ad00bac14510ff9102d434",
          "message": "feat: add `GANSampleGenerator` running the SP-EyeGAN models (#1873)",
          "timestamp": "2026-12-09T11:34:40Z",
          "tree_id": "915178c01fb8a0dd77663b77efb781ae1f476f38",
          "url": "https://github.com/pymovements/pymovements/commit/6e9f8e61aae6242b11ad00bac14510ff9102d434"
        },
        "date": 1796816563841,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 47.812094871699216,
            "unit": "iter/sec",
            "range": "stddev: 0.0037905340445933324",
            "extra": "mean: 20.91520989999367 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 11.507577259184686,
            "unit": "iter/sec",
            "range": "stddev: 0.013000124415361532",
            "extra": "mean: 86.89926449999348 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 19.269029742112675,
            "unit": "iter/sec",
            "range": "stddev: 0.005575094734408477",
            "extra": "mean: 51.89674900000227 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 4.322219783645034,
            "unit": "iter/sec",
            "range": "stddev: 0.023682951073137993",
            "extra": "mean: 231.3625983999998 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 11.062036916310301,
            "unit": "iter/sec",
            "range": "stddev: 0.028791897306454622",
            "extra": "mean: 90.39926439999135 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 11.185708226418125,
            "unit": "iter/sec",
            "range": "stddev: 0.00912659740428935",
            "extra": "mean: 89.39979299998413 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 589.8805055463944,
            "unit": "iter/sec",
            "range": "stddev: 0.0002897840156352526",
            "extra": "mean: 1.6952586000002157 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 611.8023525992608,
            "unit": "iter/sec",
            "range": "stddev: 0.00003766264006354018",
            "extra": "mean: 1.634514800002762 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 493.8106269818575,
            "unit": "iter/sec",
            "range": "stddev: 0.00008443388713465321",
            "extra": "mean: 2.025067800002489 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 410.5702796529958,
            "unit": "iter/sec",
            "range": "stddev: 0.00011511610255380086",
            "extra": "mean: 2.4356366000120033 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 688.7893879069218,
            "unit": "iter/sec",
            "range": "stddev: 0.00005358370357510308",
            "extra": "mean: 1.4518225999950118 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 719.5251939509808,
            "unit": "iter/sec",
            "range": "stddev: 0.00003530903636904786",
            "extra": "mean: 1.3898054000151205 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 292.60106133427723,
            "unit": "iter/sec",
            "range": "stddev: 0.00003610215779329599",
            "extra": "mean: 3.4176225999999588 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 299.2554404948849,
            "unit": "iter/sec",
            "range": "stddev: 0.000040802977034279226",
            "extra": "mean: 3.341626799988262 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 160.88185910949213,
            "unit": "iter/sec",
            "range": "stddev: 0.00011202861514794142",
            "extra": "mean: 6.215741200003322 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 122.2509819016259,
            "unit": "iter/sec",
            "range": "stddev: 0.001368419491578629",
            "extra": "mean: 8.179893399994853 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 12.68568113940625,
            "unit": "iter/sec",
            "range": "stddev: 0.011083221791569476",
            "extra": "mean: 78.82903480000323 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 10.319028236472802,
            "unit": "iter/sec",
            "range": "stddev: 0.0028253423348740146",
            "extra": "mean: 96.90835000000106 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 102.63699483149433,
            "unit": "iter/sec",
            "range": "stddev: 0.0017299539275961691",
            "extra": "mean: 9.743075599999429 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 71.35290676753412,
            "unit": "iter/sec",
            "range": "stddev: 0.0003426905495688758",
            "extra": "mean: 14.014846000009129 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 17.127365919948762,
            "unit": "iter/sec",
            "range": "stddev: 0.0006440576985218366",
            "extra": "mean: 58.386094200000116 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 19.924392032878377,
            "unit": "iter/sec",
            "range": "stddev: 0.0008626659207846999",
            "extra": "mean: 50.18973720000304 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 38.78591942665028,
            "unit": "iter/sec",
            "range": "stddev: 0.002516163043641166",
            "extra": "mean: 25.782552400005443 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 27.341230078456743,
            "unit": "iter/sec",
            "range": "stddev: 0.003034818880155674",
            "extra": "mean: 36.57479919997968 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 209.99711421956832,
            "unit": "iter/sec",
            "range": "stddev: 0.0004095813719948585",
            "extra": "mean: 4.761970200001997 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 223.63905014994938,
            "unit": "iter/sec",
            "range": "stddev: 0.00013454409582971984",
            "extra": "mean: 4.471491000026617 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 8.528521511476205,
            "unit": "iter/sec",
            "range": "stddev: 0.0035702975840721535",
            "extra": "mean: 117.25361759999942 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 8.46544655968688,
            "unit": "iter/sec",
            "range": "stddev: 0.004370593927075756",
            "extra": "mean: 118.12725920001412 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.8737426670893294,
            "unit": "iter/sec",
            "range": "stddev: 0.015818233188013283",
            "extra": "mean: 1.1445017367999981 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.42269009863633716,
            "unit": "iter/sec",
            "range": "stddev: 0.04188591148492032",
            "extra": "mean: 2.365799443200001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.8743660461225856,
            "unit": "iter/sec",
            "range": "stddev: 0.015233669555107845",
            "extra": "mean: 1.1436857646000136 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.558452107021647,
            "unit": "iter/sec",
            "range": "stddev: 0.022158265379627656",
            "extra": "mean: 1.7906638500000098 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.21711600506709094,
            "unit": "iter/sec",
            "range": "stddev: 0.0592457263054506",
            "extra": "mean: 4.605832719199998 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.2314472577183663,
            "unit": "iter/sec",
            "range": "stddev: 0.07556263090825878",
            "extra": "mean: 4.320638792000023 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.23357435113846514,
            "unit": "iter/sec",
            "range": "stddev: 0.040343974176818516",
            "extra": "mean: 4.281291995999982 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 4.158259428449989,
            "unit": "iter/sec",
            "range": "stddev: 0.040193391551347116",
            "extra": "mean: 240.48523599999498 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 4.063390844348441,
            "unit": "iter/sec",
            "range": "stddev: 0.03686362637673541",
            "extra": "mean: 246.09988020001765 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 4.037074489724213,
            "unit": "iter/sec",
            "range": "stddev: 0.046163611329940846",
            "extra": "mean: 247.70412400002897 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 49.679818537433704,
            "unit": "iter/sec",
            "range": "stddev: 0.004595851189014662",
            "extra": "mean: 20.12889800002995 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 59.7630838362411,
            "unit": "iter/sec",
            "range": "stddev: 0.003088573940905947",
            "extra": "mean: 16.73273760002303 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 55.43156991531235,
            "unit": "iter/sec",
            "range": "stddev: 0.0038906345374047874",
            "extra": "mean: 18.040261200030727 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 63.146891756297144,
            "unit": "iter/sec",
            "range": "stddev: 0.0034079483107906606",
            "extra": "mean: 15.836092200061103 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 5.72030817894756,
            "unit": "iter/sec",
            "range": "stddev: 0.012899419755612507",
            "extra": "mean: 174.8157562000415 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 9.803237494871864,
            "unit": "iter/sec",
            "range": "stddev: 0.008879877532124702",
            "extra": "mean: 102.0071175999874 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 6.132588496282457,
            "unit": "iter/sec",
            "range": "stddev: 0.011607610693175277",
            "extra": "mean: 163.06328079997456 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 9.004133019515997,
            "unit": "iter/sec",
            "range": "stddev: 0.008606059627036124",
            "extra": "mean: 111.06010959995274 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 5.714838943350579,
            "unit": "iter/sec",
            "range": "stddev: 0.03625330057238509",
            "extra": "mean: 174.98305900003288 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 9.363954478282137,
            "unit": "iter/sec",
            "range": "stddev: 0.00694694738750372",
            "extra": "mean: 106.79248839999218 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 50.25180329376421,
            "unit": "iter/sec",
            "range": "stddev: 0.0008796528214047564",
            "extra": "mean: 19.89978337999446 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.2751781481798183,
            "unit": "iter/sec",
            "range": "stddev: 0.012024173659581286",
            "extra": "mean: 784.2041532999872 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 3.313301592334976,
            "unit": "iter/sec",
            "range": "stddev: 0.0049675188088780485",
            "extra": "mean: 301.8137564999847 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 228.25852396048867,
            "unit": "iter/sec",
            "range": "stddev: 0.001279814386898365",
            "extra": "mean: 4.380997400005526 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 176.47035051919346,
            "unit": "iter/sec",
            "range": "stddev: 0.0016862847650744696",
            "extra": "mean: 5.66667430000507 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "71385469+kirthan98@users.noreply.github.com",
            "name": "kirthan98",
            "username": "kirthan98"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "d88b5a396e6e7d3576cf037f1400e71e137d4c69",
          "message": "feat: add `SampleGeneratorCapabilities` to check the input and output of sample generators (#1874)",
          "timestamp": "2026-12-09T12:54:47+01:00",
          "tree_id": "6e479e87bf9efcb8d6316f91ec0de0565ee33149",
          "url": "https://github.com/pymovements/pymovements/commit/d88b5a396e6e7d3576cf037f1400e71e137d4c69"
        },
        "date": 1796818173464,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.201785989777548,
            "unit": "iter/sec",
            "range": "stddev: 0.006335489620101655",
            "extra": "mean: 35.45874719999915 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.1130563277930365,
            "unit": "iter/sec",
            "range": "stddev: 0.01913186206763404",
            "extra": "mean: 140.58654309999952 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.839434457931603,
            "unit": "iter/sec",
            "range": "stddev: 0.007676746575365681",
            "extra": "mean: 72.25728790000403 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.1590843532371156,
            "unit": "iter/sec",
            "range": "stddev: 0.036548508340258495",
            "extra": "mean: 316.5474194999888 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.429544113826074,
            "unit": "iter/sec",
            "range": "stddev: 0.031789441883263235",
            "extra": "mean: 134.59776060001332 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 7.938751881434318,
            "unit": "iter/sec",
            "range": "stddev: 0.031219340557294185",
            "extra": "mean: 125.96438519997264 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 334.40514641466973,
            "unit": "iter/sec",
            "range": "stddev: 0.000058367056991629534",
            "extra": "mean: 2.9903846000024714 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 316.9448946302593,
            "unit": "iter/sec",
            "range": "stddev: 0.00006256606468474153",
            "extra": "mean: 3.155122599991955 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 277.2733866804134,
            "unit": "iter/sec",
            "range": "stddev: 0.00006417229387192415",
            "extra": "mean: 3.606548799984921 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 232.678158175365,
            "unit": "iter/sec",
            "range": "stddev: 0.000019173112608585828",
            "extra": "mean: 4.297782000003281 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 341.1368850632691,
            "unit": "iter/sec",
            "range": "stddev: 0.00004044232102082744",
            "extra": "mean: 2.931374600007075 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 350.02779220718025,
            "unit": "iter/sec",
            "range": "stddev: 0.000053037835010113355",
            "extra": "mean: 2.8569159999960902 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 149.25607488594244,
            "unit": "iter/sec",
            "range": "stddev: 0.00012748352380185992",
            "extra": "mean: 6.699894800021866 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 154.51424969029122,
            "unit": "iter/sec",
            "range": "stddev: 0.00010122517172839315",
            "extra": "mean: 6.471895000004224 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 87.53708902686016,
            "unit": "iter/sec",
            "range": "stddev: 0.00014637498638367692",
            "extra": "mean: 11.423729200009802 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 86.40172349997984,
            "unit": "iter/sec",
            "range": "stddev: 0.0003025547086665838",
            "extra": "mean: 11.573843200017109 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 6.172858161922611,
            "unit": "iter/sec",
            "range": "stddev: 0.018760131617858812",
            "extra": "mean: 161.99951039998268 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 16.655964099324457,
            "unit": "iter/sec",
            "range": "stddev: 0.01800700478156909",
            "extra": "mean: 60.03855400003886 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 55.71780828964821,
            "unit": "iter/sec",
            "range": "stddev: 0.0022457726218849854",
            "extra": "mean: 17.947583199998007 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 37.66201729060242,
            "unit": "iter/sec",
            "range": "stddev: 0.0031712583825657887",
            "extra": "mean: 26.551950000020952 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 15.962550936064432,
            "unit": "iter/sec",
            "range": "stddev: 0.0004391888946210235",
            "extra": "mean: 62.64662859998679 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 8.403895789935692,
            "unit": "iter/sec",
            "range": "stddev: 0.0008024997738381812",
            "extra": "mean: 118.99243220002518 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 16.53522950526594,
            "unit": "iter/sec",
            "range": "stddev: 0.0023058076142203595",
            "extra": "mean: 60.476934999996956 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 10.43647030392216,
            "unit": "iter/sec",
            "range": "stddev: 0.002675423231188662",
            "extra": "mean: 95.81783599999198 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 109.33713552505587,
            "unit": "iter/sec",
            "range": "stddev: 0.00013980990844129508",
            "extra": "mean: 9.146023399989645 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 105.37513061740916,
            "unit": "iter/sec",
            "range": "stddev: 0.0013065932742578879",
            "extra": "mean: 9.48990520003008 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 2.582142741442675,
            "unit": "iter/sec",
            "range": "stddev: 0.0018525635592528062",
            "extra": "mean: 387.27525939998486 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 2.5975127940155986,
            "unit": "iter/sec",
            "range": "stddev: 0.0023874613719606884",
            "extra": "mean: 384.98366679998526 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.3684581633072746,
            "unit": "iter/sec",
            "range": "stddev: 0.012356952329170445",
            "extra": "mean: 2.714012334599988 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.1721386413568704,
            "unit": "iter/sec",
            "range": "stddev: 0.03796212291955004",
            "extra": "mean: 5.809270899999978 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5161981123272524,
            "unit": "iter/sec",
            "range": "stddev: 0.013847069771378001",
            "extra": "mean: 1.937240714599966 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.33781345952953357,
            "unit": "iter/sec",
            "range": "stddev: 0.022564025423796503",
            "extra": "mean: 2.9602136083999766 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.10739870779966498,
            "unit": "iter/sec",
            "range": "stddev: 0.06784057621921773",
            "extra": "mean: 9.311098992599977 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.11080182359625963,
            "unit": "iter/sec",
            "range": "stddev: 0.09860982266898977",
            "extra": "mean: 9.025122218599995 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.10929692997175676,
            "unit": "iter/sec",
            "range": "stddev: 0.09706374255360427",
            "extra": "mean: 9.149387821400001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.9518442673416034,
            "unit": "iter/sec",
            "range": "stddev: 0.0598679492796418",
            "extra": "mean: 338.77125940000496 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.9995676837081513,
            "unit": "iter/sec",
            "range": "stddev: 0.070062766603664",
            "extra": "mean: 333.3813753999948 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.7142224319574244,
            "unit": "iter/sec",
            "range": "stddev: 0.04784729536809051",
            "extra": "mean: 368.42964239995126 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 37.00210294049231,
            "unit": "iter/sec",
            "range": "stddev: 0.004469074347212257",
            "extra": "mean: 27.02549100001761 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 37.60673279654708,
            "unit": "iter/sec",
            "range": "stddev: 0.004615615011394532",
            "extra": "mean: 26.590983200003393 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 36.647391384789515,
            "unit": "iter/sec",
            "range": "stddev: 0.005529392146919069",
            "extra": "mean: 27.287071800014928 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 37.155550859101844,
            "unit": "iter/sec",
            "range": "stddev: 0.004979012138254839",
            "extra": "mean: 26.913878999994267 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.9504097854089912,
            "unit": "iter/sec",
            "range": "stddev: 0.013557518502295252",
            "extra": "mean: 253.13829560000156 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.465674744657567,
            "unit": "iter/sec",
            "range": "stddev: 0.012686204272760347",
            "extra": "mean: 154.6628990000272 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.9087874382255348,
            "unit": "iter/sec",
            "range": "stddev: 0.010173386829259334",
            "extra": "mean: 255.83381439998902 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.45430670598462,
            "unit": "iter/sec",
            "range": "stddev: 0.010686878217798547",
            "extra": "mean: 154.93530840001313 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.924328304374076,
            "unit": "iter/sec",
            "range": "stddev: 0.011143400910429053",
            "extra": "mean: 254.82067819998522 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.294794885601665,
            "unit": "iter/sec",
            "range": "stddev: 0.01457389361753417",
            "extra": "mean: 158.86141139997108 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.763211505063758,
            "unit": "iter/sec",
            "range": "stddev: 0.0009575835502098839",
            "extra": "mean: 37.3647235800081 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6276061587763864,
            "unit": "iter/sec",
            "range": "stddev: 0.0077786048527619675",
            "extra": "mean: 1.5933559382999873 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.289221585099109,
            "unit": "iter/sec",
            "range": "stddev: 0.005685102575466832",
            "extra": "mean: 436.82970950001163 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 142.50923709204235,
            "unit": "iter/sec",
            "range": "stddev: 0.002023804516878419",
            "extra": "mean: 7.017089000021315 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 101.42341680083173,
            "unit": "iter/sec",
            "range": "stddev: 0.0027701013643328613",
            "extra": "mean: 9.859655999991901 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "39366189+M-Colley@users.noreply.github.com",
            "name": "Mark Colley",
            "username": "M-Colley"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "da29446d8b4cada4ca9ca835eb3683a1b2938e1b",
          "message": "docs: clarify measurement units in transform and detection docstrings (#1872)",
          "timestamp": "2026-12-09T12:42:24Z",
          "tree_id": "2df882a3b1148ca3b0c01b95114ec017a1fe8bee",
          "url": "https://github.com/pymovements/pymovements/commit/da29446d8b4cada4ca9ca835eb3683a1b2938e1b"
        },
        "date": 1796821028029,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.01176879733424,
            "unit": "iter/sec",
            "range": "stddev: 0.005997698999187104",
            "extra": "mean: 35.69928079997453 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.08681431658252,
            "unit": "iter/sec",
            "range": "stddev: 0.020256191920114575",
            "extra": "mean: 141.10712590000958 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.510527358335874,
            "unit": "iter/sec",
            "range": "stddev: 0.007612763935847386",
            "extra": "mean: 74.01635579998356 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.081283449484691,
            "unit": "iter/sec",
            "range": "stddev: 0.036937478243097954",
            "extra": "mean: 324.5400874000211 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.018800141141524,
            "unit": "iter/sec",
            "range": "stddev: 0.03654637642055029",
            "extra": "mean: 142.47449419999612 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 7.717123491976921,
            "unit": "iter/sec",
            "range": "stddev: 0.031799127015734216",
            "extra": "mean: 129.58196160002444 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 329.8963630604297,
            "unit": "iter/sec",
            "range": "stddev: 0.00011935683709656629",
            "extra": "mean: 3.0312549999734983 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 291.6626198469437,
            "unit": "iter/sec",
            "range": "stddev: 0.00009657572487876243",
            "extra": "mean: 3.428619000010258 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 247.52934769928711,
            "unit": "iter/sec",
            "range": "stddev: 0.0002017268015315092",
            "extra": "mean: 4.039924999983668 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 220.7401239759791,
            "unit": "iter/sec",
            "range": "stddev: 0.00036288962820952024",
            "extra": "mean: 4.530214000010346 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 356.911425575212,
            "unit": "iter/sec",
            "range": "stddev: 0.00008527743644960514",
            "extra": "mean: 2.801815600014379 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 348.056276244412,
            "unit": "iter/sec",
            "range": "stddev: 0.000035067026614702915",
            "extra": "mean: 2.873098600002777 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 143.7766520578453,
            "unit": "iter/sec",
            "range": "stddev: 0.00018126200487776764",
            "extra": "mean: 6.955232199993588 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 129.37479912974194,
            "unit": "iter/sec",
            "range": "stddev: 0.0012911035218909697",
            "extra": "mean: 7.729480599982708 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 85.703807811756,
            "unit": "iter/sec",
            "range": "stddev: 0.00023581670551973906",
            "extra": "mean: 11.668092999980217 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 77.64009635192461,
            "unit": "iter/sec",
            "range": "stddev: 0.0023866572455003726",
            "extra": "mean: 12.879942800009303 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 7.1046072870980135,
            "unit": "iter/sec",
            "range": "stddev: 0.004656718503224214",
            "extra": "mean: 140.75373340001534 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 24.25628813707793,
            "unit": "iter/sec",
            "range": "stddev: 0.0006805296728460068",
            "extra": "mean: 41.22642319998704 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 52.23845815548479,
            "unit": "iter/sec",
            "range": "stddev: 0.0006086893182455119",
            "extra": "mean: 19.14298460003465 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 41.060793781836004,
            "unit": "iter/sec",
            "range": "stddev: 0.00016417872300118687",
            "extra": "mean: 24.35413220000555 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 16.129431747675035,
            "unit": "iter/sec",
            "range": "stddev: 0.00022498770515368694",
            "extra": "mean: 61.99846439997145 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 8.303631106473189,
            "unit": "iter/sec",
            "range": "stddev: 0.003225654048527612",
            "extra": "mean: 120.42924199997742 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 16.539397819784067,
            "unit": "iter/sec",
            "range": "stddev: 0.0031095517299109536",
            "extra": "mean: 60.46169339997505 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 10.445167066627945,
            "unit": "iter/sec",
            "range": "stddev: 0.003991630686957741",
            "extra": "mean: 95.73805700006233 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 113.46526317647059,
            "unit": "iter/sec",
            "range": "stddev: 0.000503349070901842",
            "extra": "mean: 8.813270000041484 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 116.87450733027146,
            "unit": "iter/sec",
            "range": "stddev: 0.00012641790467348977",
            "extra": "mean: 8.55618579998918 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 2.6018969425234317,
            "unit": "iter/sec",
            "range": "stddev: 0.0010637640692171754",
            "extra": "mean: 384.3349764000095 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 2.635013307217761,
            "unit": "iter/sec",
            "range": "stddev: 0.0036011141684710573",
            "extra": "mean: 379.5047247999946 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.36855978355040064,
            "unit": "iter/sec",
            "range": "stddev: 0.04048868476109631",
            "extra": "mean: 2.7132640201999947 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.17198492327906642,
            "unit": "iter/sec",
            "range": "stddev: 0.03961120305174528",
            "extra": "mean: 5.814463157199998 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5154738017624968,
            "unit": "iter/sec",
            "range": "stddev: 0.009790926591843264",
            "extra": "mean: 1.9399628003999851 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.3320210084112336,
            "unit": "iter/sec",
            "range": "stddev: 0.021603940158231544",
            "extra": "mean: 3.01185760740002 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.10908062572395728,
            "unit": "iter/sec",
            "range": "stddev: 0.06586686063794002",
            "extra": "mean: 9.167530836599985 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.1126221829590921,
            "unit": "iter/sec",
            "range": "stddev: 0.04952953656938575",
            "extra": "mean: 8.879245400199988 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.11229311648544223,
            "unit": "iter/sec",
            "range": "stddev: 0.023634694251872278",
            "extra": "mean: 8.905265356400013 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.4608713409735983,
            "unit": "iter/sec",
            "range": "stddev: 0.05306688308941158",
            "extra": "mean: 406.36013079999884 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.07691176524884,
            "unit": "iter/sec",
            "range": "stddev: 0.07005915900745464",
            "extra": "mean: 325.00119479998375 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.728501604211816,
            "unit": "iter/sec",
            "range": "stddev: 0.0656473528845058",
            "extra": "mean: 366.5015254000082 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 29.262962370105093,
            "unit": "iter/sec",
            "range": "stddev: 0.005146213215384196",
            "extra": "mean: 34.172890199988615 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 34.26879677939959,
            "unit": "iter/sec",
            "range": "stddev: 0.004509330991301321",
            "extra": "mean: 29.181065400030093 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 40.81671703828452,
            "unit": "iter/sec",
            "range": "stddev: 0.0032824804147834016",
            "extra": "mean: 24.499765600012324 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 36.09167574375006,
            "unit": "iter/sec",
            "range": "stddev: 0.0035845796918461546",
            "extra": "mean: 27.707219999979316 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.7891196355721926,
            "unit": "iter/sec",
            "range": "stddev: 0.020393608937474283",
            "extra": "mean: 263.91354620002403 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 7.032192889608327,
            "unit": "iter/sec",
            "range": "stddev: 0.002985205450670383",
            "extra": "mean: 142.2031527999934 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.8639639916026756,
            "unit": "iter/sec",
            "range": "stddev: 0.01599634437904544",
            "extra": "mean: 258.8015835999613 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.7390213373534245,
            "unit": "iter/sec",
            "range": "stddev: 0.014547944819835727",
            "extra": "mean: 148.3894989999726 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.827742076988723,
            "unit": "iter/sec",
            "range": "stddev: 0.031228198566923448",
            "extra": "mean: 261.25062240000716 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.817319204190708,
            "unit": "iter/sec",
            "range": "stddev: 0.007038934322363399",
            "extra": "mean: 146.68522479998956 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.866356557448054,
            "unit": "iter/sec",
            "range": "stddev: 0.0003567865067805675",
            "extra": "mean: 37.22127329999921 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6273733470983381,
            "unit": "iter/sec",
            "range": "stddev: 0.007006119845360438",
            "extra": "mean: 1.5939472160000037 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.1383590930494005,
            "unit": "iter/sec",
            "range": "stddev: 0.008933131896557405",
            "extra": "mean: 467.64830250000387 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 140.42551655760263,
            "unit": "iter/sec",
            "range": "stddev: 0.0017132586371571073",
            "extra": "mean: 7.121212900005958 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 106.396883890723,
            "unit": "iter/sec",
            "range": "stddev: 0.00251644492345359",
            "extra": "mean: 9.398771499991199 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "39366189+M-Colley@users.noreply.github.com",
            "name": "Mark Colley",
            "username": "M-Colley"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "17a7a5e19b3c7299e396c1cee4ac8b81b9d9cd1b",
          "message": "docs: show gaze velocity and acceleration in pixel units (#1854)",
          "timestamp": "2026-12-09T15:50:17+01:00",
          "tree_id": "2e0db929d4ebfc37f8703cfcf3933c4dd542381b",
          "url": "https://github.com/pymovements/pymovements/commit/17a7a5e19b3c7299e396c1cee4ac8b81b9d9cd1b"
        },
        "date": 1796828643024,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.45601188156968,
            "unit": "iter/sec",
            "range": "stddev: 0.005800128353226691",
            "extra": "mean: 35.141958899998826 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.11294908197922,
            "unit": "iter/sec",
            "range": "stddev: 0.017484532820111417",
            "extra": "mean: 140.58866280000757 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.620463787961073,
            "unit": "iter/sec",
            "range": "stddev: 0.007707222871511411",
            "extra": "mean: 73.41893899999832 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.1336430742927357,
            "unit": "iter/sec",
            "range": "stddev: 0.029275231943430464",
            "extra": "mean: 319.1173903000106 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 8.19529092420601,
            "unit": "iter/sec",
            "range": "stddev: 0.03907859252231993",
            "extra": "mean: 122.02129360000527 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.819100936543261,
            "unit": "iter/sec",
            "range": "stddev: 0.02263037444530191",
            "extra": "mean: 113.39024320000135 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 360.3449856415787,
            "unit": "iter/sec",
            "range": "stddev: 0.00010070971014460145",
            "extra": "mean: 2.7751183999953355 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 353.9189838398656,
            "unit": "iter/sec",
            "range": "stddev: 0.00005429130570462914",
            "extra": "mean: 2.8255053999941993 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 294.11766435975045,
            "unit": "iter/sec",
            "range": "stddev: 0.00005698119649551845",
            "extra": "mean: 3.3999998000012965 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 229.88847144775934,
            "unit": "iter/sec",
            "range": "stddev: 0.0004217209959970319",
            "extra": "mean: 4.3499353999891355 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 385.346921282363,
            "unit": "iter/sec",
            "range": "stddev: 0.00003671154993726646",
            "extra": "mean: 2.595064199999797 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 384.72793233430275,
            "unit": "iter/sec",
            "range": "stddev: 0.000054611836588362885",
            "extra": "mean: 2.599239399989983 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 144.4458198898047,
            "unit": "iter/sec",
            "range": "stddev: 0.00025514022444343134",
            "extra": "mean: 6.92301099999213 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 141.71331798236196,
            "unit": "iter/sec",
            "range": "stddev: 0.0009136328384218852",
            "extra": "mean: 7.056499800000893 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 94.3821569400101,
            "unit": "iter/sec",
            "range": "stddev: 0.00026015324101707403",
            "extra": "mean: 10.595222999995713 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 92.35393463308417,
            "unit": "iter/sec",
            "range": "stddev: 0.00016063914026963281",
            "extra": "mean: 10.827909000011005 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 7.936683299414653,
            "unit": "iter/sec",
            "range": "stddev: 0.001606987053191355",
            "extra": "mean: 125.99721600000748 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 26.58184025751797,
            "unit": "iter/sec",
            "range": "stddev: 0.00015798930603736877",
            "extra": "mean: 37.61966779998147 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 56.964666457913765,
            "unit": "iter/sec",
            "range": "stddev: 0.0039490706309848",
            "extra": "mean: 17.554741600019952 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 44.93305850478424,
            "unit": "iter/sec",
            "range": "stddev: 0.00012044345264684546",
            "extra": "mean: 22.255328999995072 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 20.3423982016178,
            "unit": "iter/sec",
            "range": "stddev: 0.0004708806792534993",
            "extra": "mean: 49.15841239999281 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 10.037582757509718,
            "unit": "iter/sec",
            "range": "stddev: 0.010833655884503452",
            "extra": "mean: 99.62557960001277 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 22.49325221553469,
            "unit": "iter/sec",
            "range": "stddev: 0.0016094684299277494",
            "extra": "mean: 44.45777739998675 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 14.736994402017705,
            "unit": "iter/sec",
            "range": "stddev: 0.0011986132183330659",
            "extra": "mean: 67.8564415999972 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 142.98693822892517,
            "unit": "iter/sec",
            "range": "stddev: 0.000051207628751452615",
            "extra": "mean: 6.993645800002923 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 141.76216782230398,
            "unit": "iter/sec",
            "range": "stddev: 0.00010292070771143615",
            "extra": "mean: 7.054068200011443 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 3.8887970030967463,
            "unit": "iter/sec",
            "range": "stddev: 0.000683222093951269",
            "extra": "mean: 257.14893300001904 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 3.9634024742341096,
            "unit": "iter/sec",
            "range": "stddev: 0.0017390441807162986",
            "extra": "mean: 252.30846640000664 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.4966328786467329,
            "unit": "iter/sec",
            "range": "stddev: 0.025117659794373803",
            "extra": "mean: 2.0135598004000146 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.23809136830552682,
            "unit": "iter/sec",
            "range": "stddev: 0.005820893512918513",
            "extra": "mean: 4.200068264200013 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5125841902694136,
            "unit": "iter/sec",
            "range": "stddev: 0.011909085687555537",
            "extra": "mean: 1.9508990307999965 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.33438937166270427,
            "unit": "iter/sec",
            "range": "stddev: 0.014560368167343438",
            "extra": "mean: 2.9905256708000025 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11808929133284138,
            "unit": "iter/sec",
            "range": "stddev: 0.027032933938286385",
            "extra": "mean: 8.468168355600028 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.12102965902243297,
            "unit": "iter/sec",
            "range": "stddev: 0.03569856316741995",
            "extra": "mean: 8.262437555199995 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.11946771309526122,
            "unit": "iter/sec",
            "range": "stddev: 0.03811777375373517",
            "extra": "mean: 8.370462395999994 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.8058071930642488,
            "unit": "iter/sec",
            "range": "stddev: 0.06436524628039016",
            "extra": "mean: 356.4036768000051 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.85906415152031,
            "unit": "iter/sec",
            "range": "stddev: 0.06502140213632825",
            "extra": "mean: 349.76479959998414 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.616596277147904,
            "unit": "iter/sec",
            "range": "stddev: 0.07356915737613766",
            "extra": "mean: 382.17588580000665 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 32.15032959135593,
            "unit": "iter/sec",
            "range": "stddev: 0.003469003331993729",
            "extra": "mean: 31.103880199998457 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 35.44056230334815,
            "unit": "iter/sec",
            "range": "stddev: 0.006660958007893218",
            "extra": "mean: 28.216256600012457 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 33.585818981739045,
            "unit": "iter/sec",
            "range": "stddev: 0.006494245344099301",
            "extra": "mean: 29.774471199993968 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 41.2007351068694,
            "unit": "iter/sec",
            "range": "stddev: 0.0028643905381558203",
            "extra": "mean: 24.271411599966086 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.8996026063949607,
            "unit": "iter/sec",
            "range": "stddev: 0.012988231519351823",
            "extra": "mean: 256.43638619999365 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.03616714169508,
            "unit": "iter/sec",
            "range": "stddev: 0.012087459409987265",
            "extra": "mean: 165.6680434000009 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.8101002014826117,
            "unit": "iter/sec",
            "range": "stddev: 0.010325862089031601",
            "extra": "mean: 262.4602889999778 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.443348614409191,
            "unit": "iter/sec",
            "range": "stddev: 0.010894712753635875",
            "extra": "mean: 155.1988041999948 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.9220970769684382,
            "unit": "iter/sec",
            "range": "stddev: 0.0031633591198791844",
            "extra": "mean: 254.96564219999985 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.035052201174791,
            "unit": "iter/sec",
            "range": "stddev: 0.007853482207493472",
            "extra": "mean: 165.69864959997176 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 29.269048995149664,
            "unit": "iter/sec",
            "range": "stddev: 0.0011576155708247994",
            "extra": "mean: 34.16578380000374 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.7077480063029656,
            "unit": "iter/sec",
            "range": "stddev: 0.00625050573648886",
            "extra": "mean: 1.4129322740499959 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.2958815823457015,
            "unit": "iter/sec",
            "range": "stddev: 0.006789465869083365",
            "extra": "mean: 435.562534099995 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 139.18561134775197,
            "unit": "iter/sec",
            "range": "stddev: 0.001701830949277814",
            "extra": "mean: 7.184650700003203 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 100.77633960214519,
            "unit": "iter/sec",
            "range": "stddev: 0.002366827761301811",
            "extra": "mean: 9.922964099985165 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "690f3051047230a0807cf15478b2dcc00ad13843",
          "message": "feat: accept timedelta and polars duration literals for duration thresholds (#1889)",
          "timestamp": "2026-12-16T12:15:06Z",
          "tree_id": "715609002ea439519948a98d49e607b3a2199649",
          "url": "https://github.com/pymovements/pymovements/commit/690f3051047230a0807cf15478b2dcc00ad13843"
        },
        "date": 1797424054193,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 27.894098959846644,
            "unit": "iter/sec",
            "range": "stddev: 0.006128751631517842",
            "extra": "mean: 35.84987640000463 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 6.88103423265748,
            "unit": "iter/sec",
            "range": "stddev: 0.012370539134230385",
            "extra": "mean: 145.32699099998467 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 12.895301851453015,
            "unit": "iter/sec",
            "range": "stddev: 0.005935404463762813",
            "extra": "mean: 77.54762249999771 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.0179913768351128,
            "unit": "iter/sec",
            "range": "stddev: 0.02378453013638506",
            "extra": "mean: 331.3462084999969 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 6.879382654325935,
            "unit": "iter/sec",
            "range": "stddev: 0.022022972332047416",
            "extra": "mean: 145.3618806000236 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 7.058629581522965,
            "unit": "iter/sec",
            "range": "stddev: 0.008764223303896193",
            "extra": "mean: 141.67055919999711 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 402.5672518817564,
            "unit": "iter/sec",
            "range": "stddev: 0.00013000492088725016",
            "extra": "mean: 2.4840569999810214 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 367.2688529211446,
            "unit": "iter/sec",
            "range": "stddev: 0.00013041752626625052",
            "extra": "mean: 2.722800999993069 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 252.39554925720213,
            "unit": "iter/sec",
            "range": "stddev: 0.0014620595269181768",
            "extra": "mean: 3.9620349999950117 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 252.75591144247394,
            "unit": "iter/sec",
            "range": "stddev: 0.00032278647620066005",
            "extra": "mean: 3.956386200002271 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 396.3058587140476,
            "unit": "iter/sec",
            "range": "stddev: 0.00012607923061024991",
            "extra": "mean: 2.523303600014515 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 406.4673507945974,
            "unit": "iter/sec",
            "range": "stddev: 0.00005756034025579369",
            "extra": "mean: 2.460222199999862 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 162.16362075845706,
            "unit": "iter/sec",
            "range": "stddev: 0.00018731689798760334",
            "extra": "mean: 6.166611199989802 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 158.8433610987184,
            "unit": "iter/sec",
            "range": "stddev: 0.0008015529581702157",
            "extra": "mean: 6.295510200004628 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 99.71276541357682,
            "unit": "iter/sec",
            "range": "stddev: 0.00016973484496431637",
            "extra": "mean: 10.028806200011786 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 85.23656351269946,
            "unit": "iter/sec",
            "range": "stddev: 0.003119215658604438",
            "extra": "mean: 11.73205439999947 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 6.266449280532364,
            "unit": "iter/sec",
            "range": "stddev: 0.02227017152682545",
            "extra": "mean: 159.58000380002204 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 5.388440445332392,
            "unit": "iter/sec",
            "range": "stddev: 0.0034959988489938853",
            "extra": "mean: 185.58245380000926 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 81.63075922759897,
            "unit": "iter/sec",
            "range": "stddev: 0.00017515511618931625",
            "extra": "mean: 12.250284200001715 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 45.551408454130744,
            "unit": "iter/sec",
            "range": "stddev: 0.0003931643748020103",
            "extra": "mean: 21.953217999987373 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 10.397756959268687,
            "unit": "iter/sec",
            "range": "stddev: 0.0007000799770339924",
            "extra": "mean: 96.17458879999958 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 12.544654170519712,
            "unit": "iter/sec",
            "range": "stddev: 0.0009037410933085309",
            "extra": "mean: 79.71523059998162 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 36.585151607442725,
            "unit": "iter/sec",
            "range": "stddev: 0.0014333101605863842",
            "extra": "mean: 27.333493399999043 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 24.745119699437314,
            "unit": "iter/sec",
            "range": "stddev: 0.00437809863195888",
            "extra": "mean: 40.412009000010585 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 142.20155306841002,
            "unit": "iter/sec",
            "range": "stddev: 0.0001466375921446776",
            "extra": "mean: 7.032272000003559 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 142.69242280149135,
            "unit": "iter/sec",
            "range": "stddev: 0.00014400430420813415",
            "extra": "mean: 7.008080599985078 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 5.110870867924843,
            "unit": "iter/sec",
            "range": "stddev: 0.0010923373276221565",
            "extra": "mean: 195.66137080000772 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 5.174055597663232,
            "unit": "iter/sec",
            "range": "stddev: 0.00452677399267321",
            "extra": "mean: 193.27198580000413 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.5082222149641735,
            "unit": "iter/sec",
            "range": "stddev: 0.01698336260036029",
            "extra": "mean: 1.9676432288000114 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.2503776151751561,
            "unit": "iter/sec",
            "range": "stddev: 0.027097862874103443",
            "extra": "mean: 3.993967269399991 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.680683380520347,
            "unit": "iter/sec",
            "range": "stddev: 0.012789418760702364",
            "extra": "mean: 1.4691118200000006 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.44131134151256074,
            "unit": "iter/sec",
            "range": "stddev: 0.02748368979781038",
            "extra": "mean: 2.2659739415999978 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.12587809095547123,
            "unit": "iter/sec",
            "range": "stddev: 0.05418456529640284",
            "extra": "mean: 7.944194199399999 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.13006402107310577,
            "unit": "iter/sec",
            "range": "stddev: 0.02894683400953653",
            "extra": "mean: 7.688521327799981 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.12911284277744794,
            "unit": "iter/sec",
            "range": "stddev: 0.016346094477254998",
            "extra": "mean: 7.745162901599974 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.6978952575188657,
            "unit": "iter/sec",
            "range": "stddev: 0.04846762446290266",
            "extra": "mean: 370.65931199999795 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.7164935357141435,
            "unit": "iter/sec",
            "range": "stddev: 0.05396906499272395",
            "extra": "mean: 368.1216195999923 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.4301681781414097,
            "unit": "iter/sec",
            "range": "stddev: 0.041146887661275604",
            "extra": "mean: 411.49415459995 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 33.96871797663415,
            "unit": "iter/sec",
            "range": "stddev: 0.005027250258996612",
            "extra": "mean: 29.438850199994704 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 34.48555480461924,
            "unit": "iter/sec",
            "range": "stddev: 0.0044809185700011335",
            "extra": "mean: 28.99764859998868 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 39.05445691762335,
            "unit": "iter/sec",
            "range": "stddev: 0.0043760966988580854",
            "extra": "mean: 25.605272200027684 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 37.35741868725112,
            "unit": "iter/sec",
            "range": "stddev: 0.0038726847001265383",
            "extra": "mean: 26.76844479999545 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.9691358692929652,
            "unit": "iter/sec",
            "range": "stddev: 0.01566621320751507",
            "extra": "mean: 251.94400819998464 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.531386729804911,
            "unit": "iter/sec",
            "range": "stddev: 0.006766527866793837",
            "extra": "mean: 153.1068426000047 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.058365770437429,
            "unit": "iter/sec",
            "range": "stddev: 0.01326953730198552",
            "extra": "mean: 246.4046013999905 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.285277336824759,
            "unit": "iter/sec",
            "range": "stddev: 0.011872534997903151",
            "extra": "mean: 159.10196900001665 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.954096517102816,
            "unit": "iter/sec",
            "range": "stddev: 0.023610681174016976",
            "extra": "mean: 252.9022738000094 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.357385838518504,
            "unit": "iter/sec",
            "range": "stddev: 0.005628974404133773",
            "extra": "mean: 157.29735859999892 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 34.6585064331564,
            "unit": "iter/sec",
            "range": "stddev: 0.0009268360261978465",
            "extra": "mean: 28.852945580001688 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.826080997942036,
            "unit": "iter/sec",
            "range": "stddev: 0.008015235980521751",
            "extra": "mean: 1.2105350473999976 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.412389055002457,
            "unit": "iter/sec",
            "range": "stddev: 0.005456214757630785",
            "extra": "mean: 414.52683509997996 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 142.7915505386231,
            "unit": "iter/sec",
            "range": "stddev: 0.001601660191073452",
            "extra": "mean: 7.003215499992166 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 119.65219595380427,
            "unit": "iter/sec",
            "range": "stddev: 0.0018309131896814866",
            "extra": "mean: 8.35755660001496 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "66853113+pre-commit-ci[bot]@users.noreply.github.com",
            "name": "pre-commit-ci[bot]",
            "username": "pre-commit-ci[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "725f3db826c4758a2671da4b646c7c0b5895ab88",
          "message": "ci: pre-commit autoupdate (#1922)\n\nupdates:\n- [github.com/PyCQA/pylint: v4.2.0b1 → v4.2.0](https://github.com/PyCQA/pylint/compare/v4.2.0b1...v4.2.0)",
          "timestamp": "2026-12-16T13:49:11+01:00",
          "tree_id": "dc35cc2ea9b6b466ca0d21a00c975349f32f6afd",
          "url": "https://github.com/pymovements/pymovements/commit/725f3db826c4758a2671da4b646c7c0b5895ab88"
        },
        "date": 1797426227457,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.54616529669531,
            "unit": "iter/sec",
            "range": "stddev: 0.006071217698272944",
            "extra": "mean: 35.03097490000755 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.063389944531861,
            "unit": "iter/sec",
            "range": "stddev: 0.017765892160844815",
            "extra": "mean: 141.5750805000016 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.798212612379876,
            "unit": "iter/sec",
            "range": "stddev: 0.007360655708937299",
            "extra": "mean: 72.47315489998982 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.1102034655484214,
            "unit": "iter/sec",
            "range": "stddev: 0.02848967851057007",
            "extra": "mean: 321.5223733999892 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 8.319445032053602,
            "unit": "iter/sec",
            "range": "stddev: 0.04208096742686757",
            "extra": "mean: 120.20032539996919 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.329233115627874,
            "unit": "iter/sec",
            "range": "stddev: 0.005418381802931603",
            "extra": "mean: 120.05907220002427 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 332.79970010625027,
            "unit": "iter/sec",
            "range": "stddev: 0.000039044162626135697",
            "extra": "mean: 3.0048104000115927 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 326.89032502495047,
            "unit": "iter/sec",
            "range": "stddev: 0.000026610889904712712",
            "extra": "mean: 3.0591300000196497 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 282.57604460577227,
            "unit": "iter/sec",
            "range": "stddev: 0.00008125027889623087",
            "extra": "mean: 3.538870399984262 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 241.55725975017975,
            "unit": "iter/sec",
            "range": "stddev: 0.000043821720595917496",
            "extra": "mean: 4.139805199952207 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 365.4959806060329,
            "unit": "iter/sec",
            "range": "stddev: 0.00007468941323075622",
            "extra": "mean: 2.7360081999859176 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 350.11593038872064,
            "unit": "iter/sec",
            "range": "stddev: 0.000050107911411659366",
            "extra": "mean: 2.8561967999849003 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 127.82194423608652,
            "unit": "iter/sec",
            "range": "stddev: 0.0017546590696143978",
            "extra": "mean: 7.823382800006584 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 156.5783104656216,
            "unit": "iter/sec",
            "range": "stddev: 0.00007467043956114662",
            "extra": "mean: 6.386580599996705 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 82.38768202642608,
            "unit": "iter/sec",
            "range": "stddev: 0.0024909292221725163",
            "extra": "mean: 12.137736800013954 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 86.4062058732601,
            "unit": "iter/sec",
            "range": "stddev: 0.0001132563800225241",
            "extra": "mean: 11.573242800022854 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 7.384767111812749,
            "unit": "iter/sec",
            "range": "stddev: 0.0027586861045763755",
            "extra": "mean: 135.413884400009 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 24.740182928420413,
            "unit": "iter/sec",
            "range": "stddev: 0.000823442088507029",
            "extra": "mean: 40.42007299999568 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 57.208570502883525,
            "unit": "iter/sec",
            "range": "stddev: 0.0025076654875017335",
            "extra": "mean: 17.479898400006277 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 44.272025173179024,
            "unit": "iter/sec",
            "range": "stddev: 0.0001245890790332116",
            "extra": "mean: 22.587627199982308 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 15.720893619105741,
            "unit": "iter/sec",
            "range": "stddev: 0.0018144147261667197",
            "extra": "mean: 63.60961560001215 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 8.327370297767493,
            "unit": "iter/sec",
            "range": "stddev: 0.004364844140327382",
            "extra": "mean: 120.0859292000132 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 22.60357323435196,
            "unit": "iter/sec",
            "range": "stddev: 0.001488695409879164",
            "extra": "mean: 44.24079279997386 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 18.358415659480187,
            "unit": "iter/sec",
            "range": "stddev: 0.00045190599265332006",
            "extra": "mean: 54.47093139998742 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 137.73674777612388,
            "unit": "iter/sec",
            "range": "stddev: 0.0000531434052437649",
            "extra": "mean: 7.260226599987618 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 116.77619962778353,
            "unit": "iter/sec",
            "range": "stddev: 0.0013295989354793574",
            "extra": "mean: 8.563388800007488 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 2.663668142054676,
            "unit": "iter/sec",
            "range": "stddev: 0.0017479589814701918",
            "extra": "mean: 375.4221421999773 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 2.685510241781484,
            "unit": "iter/sec",
            "range": "stddev: 0.006787353118478825",
            "extra": "mean: 372.36871580003026 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.3843870577568917,
            "unit": "iter/sec",
            "range": "stddev: 0.035745730338130215",
            "extra": "mean: 2.601544406400012 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.19176532380685282,
            "unit": "iter/sec",
            "range": "stddev: 0.028226112847121024",
            "extra": "mean: 5.214707123000016 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5311154496020183,
            "unit": "iter/sec",
            "range": "stddev: 0.02577588544613787",
            "extra": "mean: 1.8828298079999968 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.3406019897182817,
            "unit": "iter/sec",
            "range": "stddev: 0.007245084006898163",
            "extra": "mean: 2.9359781509999947 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11069043309421257,
            "unit": "iter/sec",
            "range": "stddev: 0.09289781506249983",
            "extra": "mean: 9.034204420799984 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.11504922894517991,
            "unit": "iter/sec",
            "range": "stddev: 0.08331124743745255",
            "extra": "mean: 8.691931351200036 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.11376257520104421,
            "unit": "iter/sec",
            "range": "stddev: 0.06989002405867731",
            "extra": "mean: 8.790237019799997 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.8875880843586943,
            "unit": "iter/sec",
            "range": "stddev: 0.05520619720940317",
            "extra": "mean: 346.30978199998026 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.982239078341059,
            "unit": "iter/sec",
            "range": "stddev: 0.07021832286818246",
            "extra": "mean: 335.3185220000114 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.5244034051934316,
            "unit": "iter/sec",
            "range": "stddev: 0.06913212776241363",
            "extra": "mean: 396.1332004000269 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 32.63440191247037,
            "unit": "iter/sec",
            "range": "stddev: 0.004620973437681608",
            "extra": "mean: 30.642510399979983 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 36.43917039113617,
            "unit": "iter/sec",
            "range": "stddev: 0.00430313214283152",
            "extra": "mean: 27.442995800015524 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 33.28013392988503,
            "unit": "iter/sec",
            "range": "stddev: 0.0043987652757858705",
            "extra": "mean: 30.04795600002126 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 37.256401903552295,
            "unit": "iter/sec",
            "range": "stddev: 0.0044310422640579375",
            "extra": "mean: 26.8410245999803 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.392757388519925,
            "unit": "iter/sec",
            "range": "stddev: 0.04324698558684623",
            "extra": "mean: 294.7455079999827 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 5.85132772840259,
            "unit": "iter/sec",
            "range": "stddev: 0.012268745006658463",
            "extra": "mean: 170.90138280000247 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.886551182332402,
            "unit": "iter/sec",
            "range": "stddev: 0.011172483512551479",
            "extra": "mean: 257.2975250000127 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.81153363750576,
            "unit": "iter/sec",
            "range": "stddev: 0.011743009217503311",
            "extra": "mean: 146.8098159999954 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.874958841543211,
            "unit": "iter/sec",
            "range": "stddev: 0.013154444074951544",
            "extra": "mean: 258.06725720001396 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.5816504349365745,
            "unit": "iter/sec",
            "range": "stddev: 0.012574450937880793",
            "extra": "mean: 151.9375739999532 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 26.954824377430917,
            "unit": "iter/sec",
            "range": "stddev: 0.0010428397602263676",
            "extra": "mean: 37.09911020000163 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.6415287398509825,
            "unit": "iter/sec",
            "range": "stddev: 0.005942859866257668",
            "extra": "mean: 1.5587766188499756 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.2230641890112013,
            "unit": "iter/sec",
            "range": "stddev: 0.005020791984243135",
            "extra": "mean: 449.82956630001354 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 135.77850875493633,
            "unit": "iter/sec",
            "range": "stddev: 0.0017140641726818063",
            "extra": "mean: 7.364935800001149 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 108.45727604870042,
            "unit": "iter/sec",
            "range": "stddev: 0.0023067270641553158",
            "extra": "mean: 9.220220500014875 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49326130+cbueth@users.noreply.github.com",
            "name": "Carlson Büth",
            "username": "cbueth"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "06de366c939f0f0ace7507f940337af3b9371b55",
          "message": "perf: vectorize dynamic time warping (#1868)",
          "timestamp": "2026-12-16T14:43:10+01:00",
          "tree_id": "008bcb48e1aa6d4535c3eb7588b43cca88b3d334",
          "url": "https://github.com/pymovements/pymovements/commit/06de366c939f0f0ace7507f940337af3b9371b55"
        },
        "date": 1797429114026,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 40.73540008839017,
            "unit": "iter/sec",
            "range": "stddev: 0.00639743197125336",
            "extra": "mean: 24.54867260000242 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 10.506288701949508,
            "unit": "iter/sec",
            "range": "stddev: 0.014881606198560762",
            "extra": "mean: 95.1810890000047 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 17.044590171676216,
            "unit": "iter/sec",
            "range": "stddev: 0.005098212523546065",
            "extra": "mean: 58.66964179999741 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 4.097940321265494,
            "unit": "iter/sec",
            "range": "stddev: 0.029070323840879535",
            "extra": "mean: 244.02502760000857 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 10.646752911881066,
            "unit": "iter/sec",
            "range": "stddev: 0.023818366875616954",
            "extra": "mean: 93.9253506 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 10.44638115847835,
            "unit": "iter/sec",
            "range": "stddev: 0.004299504017120157",
            "extra": "mean: 95.72693019997587 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 600.0568373847925,
            "unit": "iter/sec",
            "range": "stddev: 0.000154388106683966",
            "extra": "mean: 1.666508799996791 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 610.7009711239008,
            "unit": "iter/sec",
            "range": "stddev: 0.00006459154815705641",
            "extra": "mean: 1.6374626000015269 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 489.25000322791595,
            "unit": "iter/sec",
            "range": "stddev: 0.00009961835623247813",
            "extra": "mean: 2.0439448000047378 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 407.1087373623514,
            "unit": "iter/sec",
            "range": "stddev: 0.00007029418283436055",
            "extra": "mean: 2.4563461999832725 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 675.6620711306388,
            "unit": "iter/sec",
            "range": "stddev: 0.00005750880715552828",
            "extra": "mean: 1.4800297999954637 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 655.2741575297471,
            "unit": "iter/sec",
            "range": "stddev: 0.00007077169856179319",
            "extra": "mean: 1.5260788000091452 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 231.64607888974456,
            "unit": "iter/sec",
            "range": "stddev: 0.0006838209345154261",
            "extra": "mean: 4.316930400000274 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 291.60196262169177,
            "unit": "iter/sec",
            "range": "stddev: 0.00004722849647723253",
            "extra": "mean: 3.429332199993951 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 236.09851918959606,
            "unit": "iter/sec",
            "range": "stddev: 0.00010202044864184156",
            "extra": "mean: 4.235520000008819 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 233.15749527709175,
            "unit": "iter/sec",
            "range": "stddev: 0.00013247579939579268",
            "extra": "mean: 4.28894639999271 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 9.316445985590331,
            "unit": "iter/sec",
            "range": "stddev: 0.02318689452733743",
            "extra": "mean: 107.33706839997694 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 9.831254924768961,
            "unit": "iter/sec",
            "range": "stddev: 0.005567814673526642",
            "extra": "mean: 101.71641440001622 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 245.65666729424342,
            "unit": "iter/sec",
            "range": "stddev: 0.0000814186037663628",
            "extra": "mean: 4.0707219999944755 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 225.43316193014425,
            "unit": "iter/sec",
            "range": "stddev: 0.0007386428078689464",
            "extra": "mean: 4.435904600006779 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 16.70483063409984,
            "unit": "iter/sec",
            "range": "stddev: 0.002133041176465845",
            "extra": "mean: 59.86292359999652 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 19.964559154159495,
            "unit": "iter/sec",
            "range": "stddev: 0.0008351123136492933",
            "extra": "mean: 50.088759400011895 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 56.23535982696418,
            "unit": "iter/sec",
            "range": "stddev: 0.0019888903960821875",
            "extra": "mean: 17.782406000014817 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 42.28912916913719,
            "unit": "iter/sec",
            "range": "stddev: 0.0038165889849633215",
            "extra": "mean: 23.64673900000298 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 268.895169444964,
            "unit": "iter/sec",
            "range": "stddev: 0.0000660612485021779",
            "extra": "mean: 3.7189213999795356 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 228.1940295498528,
            "unit": "iter/sec",
            "range": "stddev: 0.00025881455773739257",
            "extra": "mean: 4.38223559999642 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 8.543348722455859,
            "unit": "iter/sec",
            "range": "stddev: 0.000913277786573648",
            "extra": "mean: 117.05012080000188 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 8.725327330828875,
            "unit": "iter/sec",
            "range": "stddev: 0.0006756551992168463",
            "extra": "mean: 114.60888080000586 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 0.8802598268423649,
            "unit": "iter/sec",
            "range": "stddev: 0.011965064846057425",
            "extra": "mean: 1.136028215200008 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.43005922858525897,
            "unit": "iter/sec",
            "range": "stddev: 0.02101316417289671",
            "extra": "mean: 2.3252611117999775 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.8210048587788294,
            "unit": "iter/sec",
            "range": "stddev: 0.01798691639630286",
            "extra": "mean: 1.2180195882000135 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.5377595956822558,
            "unit": "iter/sec",
            "range": "stddev: 0.02447870385728201",
            "extra": "mean: 1.8595670036 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.20438083113239494,
            "unit": "iter/sec",
            "range": "stddev: 0.11228674157576676",
            "extra": "mean: 4.892826760999981 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.21639259039145503,
            "unit": "iter/sec",
            "range": "stddev: 0.09835712517140713",
            "extra": "mean: 4.621230321199983 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.2156218009911607,
            "unit": "iter/sec",
            "range": "stddev: 0.06307716254599974",
            "extra": "mean: 4.637749965000035 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 4.105155525988521,
            "unit": "iter/sec",
            "range": "stddev: 0.05212655850451412",
            "extra": "mean: 243.59613020001234 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.8928902181594025,
            "unit": "iter/sec",
            "range": "stddev: 0.046832324398615684",
            "extra": "mean: 256.87855139999556 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.5229281701881963,
            "unit": "iter/sec",
            "range": "stddev: 0.045550663867091515",
            "extra": "mean: 283.8547798000036 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 61.309144210963424,
            "unit": "iter/sec",
            "range": "stddev: 0.0023477195022909214",
            "extra": "mean: 16.310780600019825 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 50.913604409425766,
            "unit": "iter/sec",
            "range": "stddev: 0.004353222253060426",
            "extra": "mean: 19.64111579998189 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 60.78259832136188,
            "unit": "iter/sec",
            "range": "stddev: 0.004863334358191863",
            "extra": "mean: 16.452077200005988 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 62.46108596258941,
            "unit": "iter/sec",
            "range": "stddev: 0.002922935983303969",
            "extra": "mean: 16.00996820002365 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 5.629480523955667,
            "unit": "iter/sec",
            "range": "stddev: 0.013187573551516575",
            "extra": "mean: 177.63628380000682 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 8.165388907142047,
            "unit": "iter/sec",
            "range": "stddev: 0.00845140236859354",
            "extra": "mean: 122.46814100003576 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 5.5746122622766245,
            "unit": "iter/sec",
            "range": "stddev: 0.011672310483533798",
            "extra": "mean: 179.38467339997715 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 8.688199209983425,
            "unit": "iter/sec",
            "range": "stddev: 0.010089564476663636",
            "extra": "mean: 115.09864999998172 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 5.7910403349625215,
            "unit": "iter/sec",
            "range": "stddev: 0.015343259685511186",
            "extra": "mean: 172.68054479998227 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 8.582817558352142,
            "unit": "iter/sec",
            "range": "stddev: 0.00666349770862056",
            "extra": "mean: 116.51185560001522 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 48.557309032723175,
            "unit": "iter/sec",
            "range": "stddev: 0.0007996912988918689",
            "extra": "mean: 20.594221959995593 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.2112925827222683,
            "unit": "iter/sec",
            "range": "stddev: 0.013002121810938821",
            "extra": "mean: 825.5643717000169 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.724001348254339,
            "unit": "iter/sec",
            "range": "stddev: 0.01570295146660388",
            "extra": "mean: 367.1070135999912 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 200.0540866223706,
            "unit": "iter/sec",
            "range": "stddev: 0.001408153978487077",
            "extra": "mean: 4.998648200012212 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 159.18948356081304,
            "unit": "iter/sec",
            "range": "stddev: 0.0017438555476103834",
            "extra": "mean: 6.281821999994008 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49326130+cbueth@users.noreply.github.com",
            "name": "Carlson Büth",
            "username": "cbueth"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "993805d9617f2d9c2fd0b10e43124baad6076565",
          "message": "perf: compute merge line fits from sufficient statistics (#1861)",
          "timestamp": "2026-12-16T16:46:01Z",
          "tree_id": "0f23a668c0afb968dda9551f7ff9568c3a68cafb",
          "url": "https://github.com/pymovements/pymovements/commit/993805d9617f2d9c2fd0b10e43124baad6076565"
        },
        "date": 1797440057062,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 39.16790174156795,
            "unit": "iter/sec",
            "range": "stddev: 0.00650310160738933",
            "extra": "mean: 25.531109800010654 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 10.26352833437297,
            "unit": "iter/sec",
            "range": "stddev: 0.01341228676244839",
            "extra": "mean: 97.43238070001325 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 18.396201899552384,
            "unit": "iter/sec",
            "range": "stddev: 0.005379600154702332",
            "extra": "mean: 54.35904679999908 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 4.118547549446265,
            "unit": "iter/sec",
            "range": "stddev: 0.026850524760595715",
            "extra": "mean: 242.80404390000285 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 10.32252964786926,
            "unit": "iter/sec",
            "range": "stddev: 0.023644594012072768",
            "extra": "mean: 96.87547859999768 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.675343013744046,
            "unit": "iter/sec",
            "range": "stddev: 0.010442336624689094",
            "extra": "mean: 103.35550879999573 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 606.1940422345432,
            "unit": "iter/sec",
            "range": "stddev: 0.0001404792461690478",
            "extra": "mean: 1.6496367999820905 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 614.0777822884269,
            "unit": "iter/sec",
            "range": "stddev: 0.00008368339143528987",
            "extra": "mean: 1.6284581999912007 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 508.215248671124,
            "unit": "iter/sec",
            "range": "stddev: 0.00006697698999546102",
            "extra": "mean: 1.9676702000083424 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 406.0331985718492,
            "unit": "iter/sec",
            "range": "stddev: 0.00010265550109770349",
            "extra": "mean: 2.462852800010751 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 566.2044136071107,
            "unit": "iter/sec",
            "range": "stddev: 0.0001986847576034106",
            "extra": "mean: 1.7661466000049586 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 669.8383961288628,
            "unit": "iter/sec",
            "range": "stddev: 0.00011135145364590842",
            "extra": "mean: 1.4928973999985828 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 261.75819102801813,
            "unit": "iter/sec",
            "range": "stddev: 0.00007105425397340328",
            "extra": "mean: 3.8203198000132943 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 284.77493525086084,
            "unit": "iter/sec",
            "range": "stddev: 0.000058698924439311165",
            "extra": "mean: 3.5115449999807424 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 232.9957054691564,
            "unit": "iter/sec",
            "range": "stddev: 0.0001077349281934298",
            "extra": "mean: 4.291924600011043 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 228.7881785697317,
            "unit": "iter/sec",
            "range": "stddev: 0.00010620100193713796",
            "extra": "mean: 4.3708551999998235 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 10.081941544491345,
            "unit": "iter/sec",
            "range": "stddev: 0.019166163057852344",
            "extra": "mean: 99.18724440000233 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 10.081353803227548,
            "unit": "iter/sec",
            "range": "stddev: 0.0006180946316593385",
            "extra": "mean: 99.1930269999898 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 263.47166175155917,
            "unit": "iter/sec",
            "range": "stddev: 0.00006842509852826734",
            "extra": "mean: 3.7954746000082196 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 227.5717876344435,
            "unit": "iter/sec",
            "range": "stddev: 0.000653470243469051",
            "extra": "mean: 4.394217799995204 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 16.71758083927187,
            "unit": "iter/sec",
            "range": "stddev: 0.0020493251464991616",
            "extra": "mean: 59.817267199980506 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 19.854011547107262,
            "unit": "iter/sec",
            "range": "stddev: 0.0013599473405061118",
            "extra": "mean: 50.3676548000044 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 55.23202659548962,
            "unit": "iter/sec",
            "range": "stddev: 0.0027071902147246378",
            "extra": "mean: 18.10543740000412 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 42.95818849443625,
            "unit": "iter/sec",
            "range": "stddev: 0.0019968305183982234",
            "extra": "mean: 23.27844899999718 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 178.83683520848683,
            "unit": "iter/sec",
            "range": "stddev: 0.0029268061712880715",
            "extra": "mean: 5.591689200014116 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 261.83795582157046,
            "unit": "iter/sec",
            "range": "stddev: 0.00009314755695607682",
            "extra": "mean: 3.8191559999859237 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 189.0592114920496,
            "unit": "iter/sec",
            "range": "stddev: 0.0004360645321393008",
            "extra": "mean: 5.289348200005861 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 193.20275609157963,
            "unit": "iter/sec",
            "range": "stddev: 0.0004193416483241277",
            "extra": "mean: 5.175909599995521 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 1.5007868353734917,
            "unit": "iter/sec",
            "range": "stddev: 0.025379823129473646",
            "extra": "mean: 666.3171454000235 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.7278362639487324,
            "unit": "iter/sec",
            "range": "stddev: 0.021770461071525436",
            "extra": "mean: 1.3739353883999912 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.8543257598361688,
            "unit": "iter/sec",
            "range": "stddev: 0.03556166490473661",
            "extra": "mean: 1.1705136928000002 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.5374326555742108,
            "unit": "iter/sec",
            "range": "stddev: 0.031528328043717704",
            "extra": "mean: 1.8606982467999955 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.20741443664886428,
            "unit": "iter/sec",
            "range": "stddev: 0.08618919627183727",
            "extra": "mean: 4.821265174000007 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.21974962044246835,
            "unit": "iter/sec",
            "range": "stddev: 0.12050693653057903",
            "extra": "mean: 4.55063357099998 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.21284755592670546,
            "unit": "iter/sec",
            "range": "stddev: 0.030601742287678257",
            "extra": "mean: 4.698198180599979 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.8898035065993466,
            "unit": "iter/sec",
            "range": "stddev: 0.04977321109263592",
            "extra": "mean: 257.0823945999905 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 4.175032593498012,
            "unit": "iter/sec",
            "range": "stddev: 0.053281199514885566",
            "extra": "mean: 239.5190882000179 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.3456986160909388,
            "unit": "iter/sec",
            "range": "stddev: 0.05178182969715924",
            "extra": "mean: 298.89123759999165 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 47.77908982345814,
            "unit": "iter/sec",
            "range": "stddev: 0.0028762469024956093",
            "extra": "mean: 20.929657799990764 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 54.92433338223751,
            "unit": "iter/sec",
            "range": "stddev: 0.003411186649582619",
            "extra": "mean: 18.206866400009858 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 52.82924764085122,
            "unit": "iter/sec",
            "range": "stddev: 0.0029873437990382795",
            "extra": "mean: 18.9289085999917 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 54.902932329377,
            "unit": "iter/sec",
            "range": "stddev: 0.0027389901278224585",
            "extra": "mean: 18.21396340000092 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 5.346014364526246,
            "unit": "iter/sec",
            "range": "stddev: 0.029905369331358924",
            "extra": "mean: 187.05524000001787 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 9.182281574171222,
            "unit": "iter/sec",
            "range": "stddev: 0.013124568423035736",
            "extra": "mean: 108.9053948000128 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 5.513103427900468,
            "unit": "iter/sec",
            "range": "stddev: 0.012227200271989643",
            "extra": "mean: 181.38604020001594 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 8.465445284072146,
            "unit": "iter/sec",
            "range": "stddev: 0.00966468002927751",
            "extra": "mean: 118.12727700000778 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 5.229902371393888,
            "unit": "iter/sec",
            "range": "stddev: 0.02125739994705917",
            "extra": "mean: 191.2081581999928 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 8.426031674808433,
            "unit": "iter/sec",
            "range": "stddev: 0.00831298683981066",
            "extra": "mean: 118.67982919999349 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 47.2053657342313,
            "unit": "iter/sec",
            "range": "stddev: 0.0012969792866834276",
            "extra": "mean: 21.184032459997297 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.2053460448432838,
            "unit": "iter/sec",
            "range": "stddev: 0.03725496631645786",
            "extra": "mean: 829.6372683000072 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.972094105226622,
            "unit": "iter/sec",
            "range": "stddev: 0.01089170990007267",
            "extra": "mean: 336.46310130000074 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 228.57090612388205,
            "unit": "iter/sec",
            "range": "stddev: 0.0013232795889987898",
            "extra": "mean: 4.375009999995427 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 171.8401373948603,
            "unit": "iter/sec",
            "range": "stddev: 0.001536072554244269",
            "extra": "mean: 5.819362200008982 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49326130+cbueth@users.noreply.github.com",
            "name": "Carlson Büth",
            "username": "cbueth"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "03b71deba7dac462668c15e177ec178f5329f242",
          "message": "perf: vectorize regress log-densities (#1865)",
          "timestamp": "2026-12-16T17:04:38Z",
          "tree_id": "e3a9843fb03d6c130c3d7c524d2041fe93b7ec9e",
          "url": "https://github.com/pymovements/pymovements/commit/03b71deba7dac462668c15e177ec178f5329f242"
        },
        "date": 1797441367071,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.883928581227156,
            "unit": "iter/sec",
            "range": "stddev: 0.00658142587541521",
            "extra": "mean: 34.62132920000158 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.1429103014154425,
            "unit": "iter/sec",
            "range": "stddev: 0.012855710917882075",
            "extra": "mean: 139.99895810001135 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.299327697173874,
            "unit": "iter/sec",
            "range": "stddev: 0.00611382584429979",
            "extra": "mean: 75.19177080000077 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.1652292176467083,
            "unit": "iter/sec",
            "range": "stddev: 0.026607804390714734",
            "extra": "mean: 315.9328854999899 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.126696828386938,
            "unit": "iter/sec",
            "range": "stddev: 0.03414955309786858",
            "extra": "mean: 140.31746040000144 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 6.638991746308815,
            "unit": "iter/sec",
            "range": "stddev: 0.009428057532260703",
            "extra": "mean: 150.62528139999358 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 371.46829306265334,
            "unit": "iter/sec",
            "range": "stddev: 0.00013734730806918516",
            "extra": "mean: 2.6920198000084383 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 370.64272413515465,
            "unit": "iter/sec",
            "range": "stddev: 0.00007172639517901824",
            "extra": "mean: 2.6980159999993703 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 273.30929231904685,
            "unit": "iter/sec",
            "range": "stddev: 0.0001198706508021939",
            "extra": "mean: 3.6588584000014635 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 246.89882727962984,
            "unit": "iter/sec",
            "range": "stddev: 0.0002572094969917182",
            "extra": "mean: 4.050242000005255 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 418.68525293921135,
            "unit": "iter/sec",
            "range": "stddev: 0.0001254082806677443",
            "extra": "mean: 2.3884290000182773 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 411.720801910977,
            "unit": "iter/sec",
            "range": "stddev: 0.0001489120620224001",
            "extra": "mean: 2.4288304000151584 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 164.60607297659823,
            "unit": "iter/sec",
            "range": "stddev: 0.000175635864163826",
            "extra": "mean: 6.0751099999947655 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 152.92475163249776,
            "unit": "iter/sec",
            "range": "stddev: 0.0010570359167907965",
            "extra": "mean: 6.539163800005099 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 142.01809185518817,
            "unit": "iter/sec",
            "range": "stddev: 0.00017913864210562075",
            "extra": "mean: 7.041356399997767 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 134.64102440928377,
            "unit": "iter/sec",
            "range": "stddev: 0.00015131712077649516",
            "extra": "mean: 7.427156799997192 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 7.273987074386045,
            "unit": "iter/sec",
            "range": "stddev: 0.0013005797991560762",
            "extra": "mean: 137.47618600001488 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 5.6416279742107465,
            "unit": "iter/sec",
            "range": "stddev: 0.0005628151048287136",
            "extra": "mean: 177.25380059997633 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 179.20308745378597,
            "unit": "iter/sec",
            "range": "stddev: 0.0017375041942978265",
            "extra": "mean: 5.580261000011433 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 164.81593208365013,
            "unit": "iter/sec",
            "range": "stddev: 0.00018297937180204805",
            "extra": "mean: 6.06737460000204 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 45.024412506665435,
            "unit": "iter/sec",
            "range": "stddev: 0.00013160425654837603",
            "extra": "mean: 22.21017319997145 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 41.33848012843771,
            "unit": "iter/sec",
            "range": "stddev: 0.0002455585706890791",
            "extra": "mean: 24.190536200001134 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 35.54471861857361,
            "unit": "iter/sec",
            "range": "stddev: 0.0021551239107675986",
            "extra": "mean: 28.133574799983307 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 27.530029535977985,
            "unit": "iter/sec",
            "range": "stddev: 0.0027475632063023976",
            "extra": "mean: 36.323971199999505 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 170.1520614947986,
            "unit": "iter/sec",
            "range": "stddev: 0.00018371507799753718",
            "extra": "mean: 5.877095999983339 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 158.25876365084966,
            "unit": "iter/sec",
            "range": "stddev: 0.0003873669412017649",
            "extra": "mean: 6.318765399976201 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 129.84296739574796,
            "unit": "iter/sec",
            "range": "stddev: 0.00014185428707889358",
            "extra": "mean: 7.70161080000662 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 127.58175068605685,
            "unit": "iter/sec",
            "range": "stddev: 0.0002765912967700347",
            "extra": "mean: 7.8381115999945905 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 1.2891888583150417,
            "unit": "iter/sec",
            "range": "stddev: 0.034644704147595615",
            "extra": "mean: 775.6815407999966 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.5274618830274139,
            "unit": "iter/sec",
            "range": "stddev: 0.027302049957109706",
            "extra": "mean: 1.8958715922000124 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6964235680231846,
            "unit": "iter/sec",
            "range": "stddev: 0.015762413734072698",
            "extra": "mean: 1.435907752000014 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.4575558990757094,
            "unit": "iter/sec",
            "range": "stddev: 0.03081932582296591",
            "extra": "mean: 2.1855253140000173 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.1255651851117928,
            "unit": "iter/sec",
            "range": "stddev: 0.03507512734573143",
            "extra": "mean: 7.9639909669999955 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.13058277179372021,
            "unit": "iter/sec",
            "range": "stddev: 0.10439926449613966",
            "extra": "mean: 7.657978049199983 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.1305109717488279,
            "unit": "iter/sec",
            "range": "stddev: 0.04810758780616315",
            "extra": "mean: 7.662191052599996 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.7924081410365904,
            "unit": "iter/sec",
            "range": "stddev: 0.06065530924427945",
            "extra": "mean: 358.11383920001845 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.729053026999539,
            "unit": "iter/sec",
            "range": "stddev: 0.05001469510868372",
            "extra": "mean: 366.42747140001575 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.4707498988437533,
            "unit": "iter/sec",
            "range": "stddev: 0.048647704912584085",
            "extra": "mean: 404.73542079996605 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 35.679255566327605,
            "unit": "iter/sec",
            "range": "stddev: 0.0033757436629653385",
            "extra": "mean: 28.027490599993143 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 37.96953708596458,
            "unit": "iter/sec",
            "range": "stddev: 0.0035863466254419025",
            "extra": "mean: 26.336902599996392 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 39.80332730183417,
            "unit": "iter/sec",
            "range": "stddev: 0.0015618573500034965",
            "extra": "mean: 25.123527799996737 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 39.11075258543737,
            "unit": "iter/sec",
            "range": "stddev: 0.003916629680366222",
            "extra": "mean: 25.56841620000796 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.0558610037092,
            "unit": "iter/sec",
            "range": "stddev: 0.01353915658977411",
            "extra": "mean: 246.55677280002237 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.59903329758186,
            "unit": "iter/sec",
            "range": "stddev: 0.009081535446008383",
            "extra": "mean: 151.53734719999647 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.186452595193797,
            "unit": "iter/sec",
            "range": "stddev: 0.012345213037766764",
            "extra": "mean: 238.8657167999554 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.444593069935603,
            "unit": "iter/sec",
            "range": "stddev: 0.008568131852259313",
            "extra": "mean: 155.16883520001556 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.185392408768819,
            "unit": "iter/sec",
            "range": "stddev: 0.012341314203262833",
            "extra": "mean: 238.92622299999857 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.453319302406459,
            "unit": "iter/sec",
            "range": "stddev: 0.006469378483743235",
            "extra": "mean: 154.95901459999004 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 35.93443022381042,
            "unit": "iter/sec",
            "range": "stddev: 0.0007351006830830296",
            "extra": "mean: 27.82846406000317 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.8564227336346042,
            "unit": "iter/sec",
            "range": "stddev: 0.0068414383745432975",
            "extra": "mean: 1.1676476589499942 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.4782237641444196,
            "unit": "iter/sec",
            "range": "stddev: 0.0023204425352320013",
            "extra": "mean: 403.5148134999986 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 144.11790066390083,
            "unit": "iter/sec",
            "range": "stddev: 0.0015415348410691184",
            "extra": "mean: 6.938763300001938 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 124.00464263463518,
            "unit": "iter/sec",
            "range": "stddev: 0.0017297555969216314",
            "extra": "mean: 8.064214199998787 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "66853113+pre-commit-ci[bot]@users.noreply.github.com",
            "name": "pre-commit-ci[bot]",
            "username": "pre-commit-ci[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "cb8f2c8589c7ba04cc5813255c4bddc7fa5102ea",
          "message": "ci: pre-commit autoupdate (#1932)",
          "timestamp": "2026-12-23T12:39:10+01:00",
          "tree_id": "1e0d1e98ab2e4212e3256b7f10f430f9eebb70b0",
          "url": "https://github.com/pymovements/pymovements/commit/cb8f2c8589c7ba04cc5813255c4bddc7fa5102ea"
        },
        "date": 1798026654153,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 29.506715842124972,
            "unit": "iter/sec",
            "range": "stddev: 0.004962705732551124",
            "extra": "mean: 33.89058970000178 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 6.973365485058079,
            "unit": "iter/sec",
            "range": "stddev: 0.013798758183221257",
            "extra": "mean: 143.40278049999142 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.11142867894556,
            "unit": "iter/sec",
            "range": "stddev: 0.005791813459406875",
            "extra": "mean: 76.26933910000275 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.1173468423873927,
            "unit": "iter/sec",
            "range": "stddev: 0.026087834973420328",
            "extra": "mean: 320.7856073000073 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 6.794381729008736,
            "unit": "iter/sec",
            "range": "stddev: 0.025819747973280162",
            "extra": "mean: 147.1804264000184 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 7.035694173177246,
            "unit": "iter/sec",
            "range": "stddev: 0.011342052701710953",
            "extra": "mean: 142.13238600000295 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 371.0098539468123,
            "unit": "iter/sec",
            "range": "stddev: 0.00011117768582489981",
            "extra": "mean: 2.695346200005133 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 368.6147538640597,
            "unit": "iter/sec",
            "range": "stddev: 0.00010709969014691717",
            "extra": "mean: 2.7128594000032535 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 296.58235107281985,
            "unit": "iter/sec",
            "range": "stddev: 0.00011083882072050482",
            "extra": "mean: 3.371744799994758 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 245.37937147554996,
            "unit": "iter/sec",
            "range": "stddev: 0.00007670930613615461",
            "extra": "mean: 4.075322200014853 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 391.2652383117418,
            "unit": "iter/sec",
            "range": "stddev: 0.00008074132910102393",
            "extra": "mean: 2.555811000013364 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 385.70675671661905,
            "unit": "iter/sec",
            "range": "stddev: 0.00015850271708781798",
            "extra": "mean: 2.592643200011935 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 159.67771671635424,
            "unit": "iter/sec",
            "range": "stddev: 0.00010156390535893434",
            "extra": "mean: 6.2626145999843175 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 165.4185451461716,
            "unit": "iter/sec",
            "range": "stddev: 0.00007919481486617195",
            "extra": "mean: 6.04527139998936 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 147.42646611123945,
            "unit": "iter/sec",
            "range": "stddev: 0.00022166744407209083",
            "extra": "mean: 6.783042600000044 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 122.66718298089023,
            "unit": "iter/sec",
            "range": "stddev: 0.0023645284374661257",
            "extra": "mean: 8.152139600008468 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 6.997262973007253,
            "unit": "iter/sec",
            "range": "stddev: 0.006831339893151741",
            "extra": "mean: 142.91302239998913 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 5.465238834255064,
            "unit": "iter/sec",
            "range": "stddev: 0.0012296887932022804",
            "extra": "mean: 182.97462019997965 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 193.98799392783937,
            "unit": "iter/sec",
            "range": "stddev: 0.00042997437321754087",
            "extra": "mean: 5.154958200000692 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 156.05174600986254,
            "unit": "iter/sec",
            "range": "stddev: 0.0002199688770220666",
            "extra": "mean: 6.408130800002709 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 43.70971406780731,
            "unit": "iter/sec",
            "range": "stddev: 0.0003211548593193412",
            "extra": "mean: 22.878209600014543 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 40.3105004984174,
            "unit": "iter/sec",
            "range": "stddev: 0.00018338785101732144",
            "extra": "mean: 24.807431999988694 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 38.91334666228179,
            "unit": "iter/sec",
            "range": "stddev: 0.0004648808097096553",
            "extra": "mean: 25.698123800009398 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 27.066348579327087,
            "unit": "iter/sec",
            "range": "stddev: 0.003294540483512118",
            "extra": "mean: 36.94624700000304 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 151.46865981681228,
            "unit": "iter/sec",
            "range": "stddev: 0.00030702586888832283",
            "extra": "mean: 6.602025799986677 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 149.86056373698426,
            "unit": "iter/sec",
            "range": "stddev: 0.0010648260860086059",
            "extra": "mean: 6.6728696000041055 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 125.60947286373485,
            "unit": "iter/sec",
            "range": "stddev: 0.00015101150564178272",
            "extra": "mean: 7.961182999986249 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 126.03741395396429,
            "unit": "iter/sec",
            "range": "stddev: 0.00015165036124624318",
            "extra": "mean: 7.934152000018457 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 1.2434749259454863,
            "unit": "iter/sec",
            "range": "stddev: 0.021074331761858453",
            "extra": "mean: 804.1979610000112 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.5036771991499002,
            "unit": "iter/sec",
            "range": "stddev: 0.0417751883735677",
            "extra": "mean: 1.985398587999987 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6885810844129396,
            "unit": "iter/sec",
            "range": "stddev: 0.02647951225690138",
            "extra": "mean: 1.452261792600018 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.4373889459460965,
            "unit": "iter/sec",
            "range": "stddev: 0.023721345856585002",
            "extra": "mean: 2.286294633800003 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.12429945295061491,
            "unit": "iter/sec",
            "range": "stddev: 0.05093215591301903",
            "extra": "mean: 8.045087699599993 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.1285629562417572,
            "unit": "iter/sec",
            "range": "stddev: 0.07933268443934301",
            "extra": "mean: 7.778290335199995 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.12817321432034257,
            "unit": "iter/sec",
            "range": "stddev: 0.04503008802421412",
            "extra": "mean: 7.801942124200036 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.6811916326703362,
            "unit": "iter/sec",
            "range": "stddev: 0.045029787962440636",
            "extra": "mean: 372.9684919999727 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.7129483913354404,
            "unit": "iter/sec",
            "range": "stddev: 0.05129385699100796",
            "extra": "mean: 368.6026623999851 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.4383659897960794,
            "unit": "iter/sec",
            "range": "stddev: 0.039714643788773575",
            "extra": "mean: 410.1107069999898 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 33.035262764470005,
            "unit": "iter/sec",
            "range": "stddev: 0.003794025716206691",
            "extra": "mean: 30.270683999992798 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 36.33784864780701,
            "unit": "iter/sec",
            "range": "stddev: 0.004342537869096918",
            "extra": "mean: 27.5195157999633 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 33.755902776547096,
            "unit": "iter/sec",
            "range": "stddev: 0.004082731366693568",
            "extra": "mean: 29.62444840002263 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 36.99734984283624,
            "unit": "iter/sec",
            "range": "stddev: 0.0040412494468469095",
            "extra": "mean: 27.02896299999793 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.9873077264497963,
            "unit": "iter/sec",
            "range": "stddev: 0.014400774395724803",
            "extra": "mean: 250.79579219996052 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.335468880512394,
            "unit": "iter/sec",
            "range": "stddev: 0.010990562686565416",
            "extra": "mean: 157.8415140000061 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.073399740247686,
            "unit": "iter/sec",
            "range": "stddev: 0.016573620782224435",
            "extra": "mean: 245.49517939999532 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.555473571782345,
            "unit": "iter/sec",
            "range": "stddev: 0.010372214882546275",
            "extra": "mean: 152.54428060002283 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.011952402177254,
            "unit": "iter/sec",
            "range": "stddev: 0.003130230155035896",
            "extra": "mean: 249.25520040001174 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.519576399858522,
            "unit": "iter/sec",
            "range": "stddev: 0.009067735777621396",
            "extra": "mean: 153.3841984000219 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 35.22675494921887,
            "unit": "iter/sec",
            "range": "stddev: 0.000659791368923116",
            "extra": "mean: 28.387514019998434 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.8538903216820024,
            "unit": "iter/sec",
            "range": "stddev: 0.005560676484765575",
            "extra": "mean: 1.1711105918500038 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.443076651769014,
            "unit": "iter/sec",
            "range": "stddev: 0.003471702435550218",
            "extra": "mean: 409.3199447000188 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 140.39593000049004,
            "unit": "iter/sec",
            "range": "stddev: 0.0017106689753217073",
            "extra": "mean: 7.122713600006136 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 118.31414039358137,
            "unit": "iter/sec",
            "range": "stddev: 0.0021901046431770954",
            "extra": "mean: 8.452075100012735 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "66853113+pre-commit-ci[bot]@users.noreply.github.com",
            "name": "pre-commit-ci[bot]",
            "username": "pre-commit-ci[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "46753793eb077cc4415e8e5d3883e7c1b2378fe7",
          "message": "ci: pre-commit autoupdate (#1937)\n\nupdates:\n- [github.com/jsh9/pydoclint: 0.12.0 → 0.12.1](https://github.com/jsh9/pydoclint/compare/0.12.0...0.12.1)\n- [github.com/hhatto/autopep8: v2.3.2 → v2.4.0](https://github.com/hhatto/autopep8/compare/v2.3.2...v2.4.0)",
          "timestamp": "2026-12-29T17:09:25+01:00",
          "tree_id": "f00b397d2f00a765c24e0df3b8055516930cb8d9",
          "url": "https://github.com/pymovements/pymovements/commit/46753793eb077cc4415e8e5d3883e7c1b2378fe7"
        },
        "date": 1798561033814,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 42.510523947815805,
            "unit": "iter/sec",
            "range": "stddev: 0.004080728984758495",
            "extra": "mean: 23.523586800001794 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 11.124714708916468,
            "unit": "iter/sec",
            "range": "stddev: 0.012593011519285022",
            "extra": "mean: 89.8899455999981 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 19.34059715489666,
            "unit": "iter/sec",
            "range": "stddev: 0.006003038719107461",
            "extra": "mean: 51.704711700011785 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 4.138725508227194,
            "unit": "iter/sec",
            "range": "stddev: 0.023894454104019303",
            "extra": "mean: 241.6202761000079 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 10.634071145820382,
            "unit": "iter/sec",
            "range": "stddev: 0.024851245282874176",
            "extra": "mean: 94.03736219999246 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.92703720965223,
            "unit": "iter/sec",
            "range": "stddev: 0.018004386610886325",
            "extra": "mean: 100.73499059998312 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 577.7723800990303,
            "unit": "iter/sec",
            "range": "stddev: 0.000176335214893357",
            "extra": "mean: 1.7307854000023326 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 610.5480975801922,
            "unit": "iter/sec",
            "range": "stddev: 0.00002086604524676397",
            "extra": "mean: 1.6378725999857124 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 495.4775779554706,
            "unit": "iter/sec",
            "range": "stddev: 0.000040274864757396835",
            "extra": "mean: 2.018254799997976 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 373.5150070475958,
            "unit": "iter/sec",
            "range": "stddev: 0.00011240582356329565",
            "extra": "mean: 2.67726860000721 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 687.2035146339496,
            "unit": "iter/sec",
            "range": "stddev: 0.00004199920203519453",
            "extra": "mean: 1.4551729999993768 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 646.3927728082571,
            "unit": "iter/sec",
            "range": "stddev: 0.000044043804106234734",
            "extra": "mean: 1.547047000008206 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 194.76671952476173,
            "unit": "iter/sec",
            "range": "stddev: 0.00004809564093334924",
            "extra": "mean: 5.134347400007755 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 279.24764429614834,
            "unit": "iter/sec",
            "range": "stddev: 0.00018049802171466952",
            "extra": "mean: 3.581050799982677 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 243.4631483710552,
            "unit": "iter/sec",
            "range": "stddev: 0.00012614798690730315",
            "extra": "mean: 4.10739779999858 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 222.5109920434927,
            "unit": "iter/sec",
            "range": "stddev: 0.00012023229076520877",
            "extra": "mean: 4.494159999990188 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 11.441514043104666,
            "unit": "iter/sec",
            "range": "stddev: 0.009556271598254795",
            "extra": "mean: 87.40102020000222 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 10.021268920689026,
            "unit": "iter/sec",
            "range": "stddev: 0.0015000406634286345",
            "extra": "mean: 99.78776220000327 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 246.36501963601782,
            "unit": "iter/sec",
            "range": "stddev: 0.00009861891955028096",
            "extra": "mean: 4.05901780000022 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 229.34832965594097,
            "unit": "iter/sec",
            "range": "stddev: 0.0007416754023106526",
            "extra": "mean: 4.360180000003311 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 78.72056163903436,
            "unit": "iter/sec",
            "range": "stddev: 0.0003494021210480563",
            "extra": "mean: 12.703161400008867 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 74.98585316900567,
            "unit": "iter/sec",
            "range": "stddev: 0.00023977011344880104",
            "extra": "mean: 13.335848799988526 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 59.49750454369496,
            "unit": "iter/sec",
            "range": "stddev: 0.0021465969711715925",
            "extra": "mean: 16.807427600019764 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 45.33237593773241,
            "unit": "iter/sec",
            "range": "stddev: 0.0019790564170287395",
            "extra": "mean: 22.059289399999216 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 234.07378361511272,
            "unit": "iter/sec",
            "range": "stddev: 0.00010816506099610195",
            "extra": "mean: 4.272157199989124 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 237.55411245086256,
            "unit": "iter/sec",
            "range": "stddev: 0.00022275494131612935",
            "extra": "mean: 4.209567200007314 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 198.77678333288281,
            "unit": "iter/sec",
            "range": "stddev: 0.00014206583413067274",
            "extra": "mean: 5.0307685999996465 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 198.93888386561338,
            "unit": "iter/sec",
            "range": "stddev: 0.00011131579648433124",
            "extra": "mean: 5.026669400012906 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 2.070326438472795,
            "unit": "iter/sec",
            "range": "stddev: 0.06125713828812451",
            "extra": "mean: 483.01561599998877 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.9237716657674385,
            "unit": "iter/sec",
            "range": "stddev: 0.042431076893983365",
            "extra": "mean: 1.0825185888000077 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.8083881266094401,
            "unit": "iter/sec",
            "range": "stddev: 0.02830081397407861",
            "extra": "mean: 1.2370295494000174 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.5492523576523157,
            "unit": "iter/sec",
            "range": "stddev: 0.03298360492307757",
            "extra": "mean: 1.8206567274000007 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.21638596262449558,
            "unit": "iter/sec",
            "range": "stddev: 0.052069978371317355",
            "extra": "mean: 4.621371866599986 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.2262505518789441,
            "unit": "iter/sec",
            "range": "stddev: 0.07395638342947415",
            "extra": "mean: 4.419878721599991 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.2272794826181414,
            "unit": "iter/sec",
            "range": "stddev: 0.08051565416256293",
            "extra": "mean: 4.399869220400012 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 4.133194712595585,
            "unit": "iter/sec",
            "range": "stddev: 0.04483939880486711",
            "extra": "mean: 241.94359800001166 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 4.214909718964774,
            "unit": "iter/sec",
            "range": "stddev: 0.04663409120251836",
            "extra": "mean: 237.25300579999384 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.7882149689983273,
            "unit": "iter/sec",
            "range": "stddev: 0.05597673931782421",
            "extra": "mean: 263.9765716000056 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 50.05193438765264,
            "unit": "iter/sec",
            "range": "stddev: 0.00417139774707542",
            "extra": "mean: 19.979247799994937 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 58.50843396153955,
            "unit": "iter/sec",
            "range": "stddev: 0.0019689496803005856",
            "extra": "mean: 17.091552999988835 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 59.50734015896376,
            "unit": "iter/sec",
            "range": "stddev: 0.003850003378200272",
            "extra": "mean: 16.80464960001018 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 65.51355816197228,
            "unit": "iter/sec",
            "range": "stddev: 0.002759263669350238",
            "extra": "mean: 15.26401599998053 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 5.863508053981681,
            "unit": "iter/sec",
            "range": "stddev: 0.014198976041869385",
            "extra": "mean: 170.54636760001358 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 9.561897603559116,
            "unit": "iter/sec",
            "range": "stddev: 0.0062750398415190554",
            "extra": "mean: 104.58175159999428 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 5.798408393720646,
            "unit": "iter/sec",
            "range": "stddev: 0.01145799142651075",
            "extra": "mean: 172.4611189999905 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 9.118082701504854,
            "unit": "iter/sec",
            "range": "stddev: 0.01009276794952742",
            "extra": "mean: 109.67217920001531 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 5.735902146555879,
            "unit": "iter/sec",
            "range": "stddev: 0.008693829584383379",
            "extra": "mean: 174.34049159999176 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 9.63939536676653,
            "unit": "iter/sec",
            "range": "stddev: 0.009632981217778063",
            "extra": "mean: 103.74094659999855 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 53.46395218421379,
            "unit": "iter/sec",
            "range": "stddev: 0.0019581878741633247",
            "extra": "mean: 18.70419149999293 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.6573816901441025,
            "unit": "iter/sec",
            "range": "stddev: 0.018070799270716777",
            "extra": "mean: 603.3613174000095 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 3.4436247504866095,
            "unit": "iter/sec",
            "range": "stddev: 0.004139856750721923",
            "extra": "mean: 290.39168679998966 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 221.92810337242057,
            "unit": "iter/sec",
            "range": "stddev: 0.0013713540786309379",
            "extra": "mean: 4.505963800005475 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 167.28974289010705,
            "unit": "iter/sec",
            "range": "stddev: 0.0017478878880800362",
            "extra": "mean: 5.9776528000099916 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "0aa3f80ed7c8e34948cade10b5bce18550acf645",
          "message": "fix!: make blink `minimum_gap` a time in milliseconds (#1863)",
          "timestamp": "2026-12-30T12:31:30+01:00",
          "tree_id": "11d71d98b55de1bc41431be86af945cf6b8a6c6b",
          "url": "https://github.com/pymovements/pymovements/commit/0aa3f80ed7c8e34948cade10b5bce18550acf645"
        },
        "date": 1798631039658,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 28.669131250581408,
            "unit": "iter/sec",
            "range": "stddev: 0.006055099792666502",
            "extra": "mean: 34.88072210000155 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 6.701506135089943,
            "unit": "iter/sec",
            "range": "stddev: 0.02055690829113342",
            "extra": "mean: 149.2201871999896 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 13.984051818180744,
            "unit": "iter/sec",
            "range": "stddev: 0.007345927341915458",
            "extra": "mean: 71.51003250001509 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.1167678680362085,
            "unit": "iter/sec",
            "range": "stddev: 0.035400604941095204",
            "extra": "mean: 320.845196800002 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 8.369499012653128,
            "unit": "iter/sec",
            "range": "stddev: 0.0410533653224989",
            "extra": "mean: 119.48146459999407 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.394239740397595,
            "unit": "iter/sec",
            "range": "stddev: 0.022251001867319594",
            "extra": "mean: 119.12931139999046 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 359.8413588997286,
            "unit": "iter/sec",
            "range": "stddev: 0.00009542148884668761",
            "extra": "mean: 2.779002399995534 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 356.2080654041959,
            "unit": "iter/sec",
            "range": "stddev: 0.000027661140753693817",
            "extra": "mean: 2.807348000010279 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 285.05387290179203,
            "unit": "iter/sec",
            "range": "stddev: 0.00005822702261952667",
            "extra": "mean: 3.5081087999969895 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 239.8807274638896,
            "unit": "iter/sec",
            "range": "stddev: 0.00004496937193184068",
            "extra": "mean: 4.168738400005623 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 385.97550290629596,
            "unit": "iter/sec",
            "range": "stddev: 0.0000853720381377504",
            "extra": "mean: 2.5908380000032594 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 392.9719945364095,
            "unit": "iter/sec",
            "range": "stddev: 0.000025887263530753824",
            "extra": "mean: 2.544710600000144 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 149.99734654700035,
            "unit": "iter/sec",
            "range": "stddev: 0.00014184520167116822",
            "extra": "mean: 6.6667845999973 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 156.75612634298642,
            "unit": "iter/sec",
            "range": "stddev: 0.00006605488394723865",
            "extra": "mean: 6.379335999997693 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 143.57062322229856,
            "unit": "iter/sec",
            "range": "stddev: 0.00008996053827420022",
            "extra": "mean: 6.965213199998743 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 129.87859053267874,
            "unit": "iter/sec",
            "range": "stddev: 0.0008840447416716672",
            "extra": "mean: 7.699498399995264 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 7.957449936432013,
            "unit": "iter/sec",
            "range": "stddev: 0.0026087772728270653",
            "extra": "mean: 125.66839979999713 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 25.43421702247661,
            "unit": "iter/sec",
            "range": "stddev: 0.0055831982798186875",
            "extra": "mean: 39.31711360000918 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 161.00602230139492,
            "unit": "iter/sec",
            "range": "stddev: 0.00005597564991561625",
            "extra": "mean: 6.2109478000024865 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 121.27886133718583,
            "unit": "iter/sec",
            "range": "stddev: 0.0001658887485321183",
            "extra": "mean: 8.24545999998918 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 48.10888264033165,
            "unit": "iter/sec",
            "range": "stddev: 0.0002024863126616179",
            "extra": "mean: 20.78618219999271 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 45.7587006257101,
            "unit": "iter/sec",
            "range": "stddev: 0.00030731552334029537",
            "extra": "mean: 21.85376739998901 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 32.13010007023712,
            "unit": "iter/sec",
            "range": "stddev: 0.0017070732847537175",
            "extra": "mean: 31.1234635999881 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 25.544223644085935,
            "unit": "iter/sec",
            "range": "stddev: 0.0002729427315117644",
            "extra": "mean: 39.14779380000937 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 138.12417589951633,
            "unit": "iter/sec",
            "range": "stddev: 0.000012557133330726732",
            "extra": "mean: 7.239862199992331 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 140.54814168813596,
            "unit": "iter/sec",
            "range": "stddev: 0.0006983140975259",
            "extra": "mean: 7.114999799989619 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 116.16767847133056,
            "unit": "iter/sec",
            "range": "stddev: 0.00011764210464022153",
            "extra": "mean: 8.6082464000242 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 118.30467694349444,
            "unit": "iter/sec",
            "range": "stddev: 0.0000357731228620468",
            "extra": "mean: 8.45275120000224 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 1.271739336683232,
            "unit": "iter/sec",
            "range": "stddev: 0.03659381433327791",
            "extra": "mean: 786.3246588000152 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.866947662517511,
            "unit": "iter/sec",
            "range": "stddev: 0.024363533869714012",
            "extra": "mean: 1.1534721682000053 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5159577659695517,
            "unit": "iter/sec",
            "range": "stddev: 0.014452310668611395",
            "extra": "mean: 1.9381431310000152 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.33292948633735325,
            "unit": "iter/sec",
            "range": "stddev: 0.014220787449421322",
            "extra": "mean: 3.0036390318000032 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11841464599101215,
            "unit": "iter/sec",
            "range": "stddev: 0.05647209141693604",
            "extra": "mean: 8.444901317999983 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.12120079827802384,
            "unit": "iter/sec",
            "range": "stddev: 0.0463997132740262",
            "extra": "mean: 8.250770739199993 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.11984409265212848,
            "unit": "iter/sec",
            "range": "stddev: 0.05489067117079749",
            "extra": "mean: 8.344174317400029 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.940196394170188,
            "unit": "iter/sec",
            "range": "stddev: 0.0662370632439796",
            "extra": "mean: 340.11333459995967 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 2.901606747326893,
            "unit": "iter/sec",
            "range": "stddev: 0.06402271510412284",
            "extra": "mean: 344.63663999997607 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.68635709538465,
            "unit": "iter/sec",
            "range": "stddev: 0.07304031951142287",
            "extra": "mean: 372.2513293999782 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 36.91701162845017,
            "unit": "iter/sec",
            "range": "stddev: 0.004565665183543994",
            "extra": "mean: 27.087783000001764 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 35.420360228026766,
            "unit": "iter/sec",
            "range": "stddev: 0.005968080683287274",
            "extra": "mean: 28.232349800009615 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 37.014149954256375,
            "unit": "iter/sec",
            "range": "stddev: 0.008249126699694753",
            "extra": "mean: 27.016695000043 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 37.46087745165098,
            "unit": "iter/sec",
            "range": "stddev: 0.005320378837866364",
            "extra": "mean: 26.69451620001837 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.9056030887197637,
            "unit": "iter/sec",
            "range": "stddev: 0.029732946435722604",
            "extra": "mean: 256.0424029999922 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.248578464021109,
            "unit": "iter/sec",
            "range": "stddev: 0.013487974522026316",
            "extra": "mean: 160.03639959999418 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.8126410858778526,
            "unit": "iter/sec",
            "range": "stddev: 0.011011448889324212",
            "extra": "mean: 262.28537580000193 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.068450573802829,
            "unit": "iter/sec",
            "range": "stddev: 0.012744942887181464",
            "extra": "mean: 164.7867092000297 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 3.8582611200029446,
            "unit": "iter/sec",
            "range": "stddev: 0.005397376119189902",
            "extra": "mean: 259.18411659997673 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.566147769222215,
            "unit": "iter/sec",
            "range": "stddev: 0.013377406849236126",
            "extra": "mean: 152.29629840000598 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 31.925353048739403,
            "unit": "iter/sec",
            "range": "stddev: 0.00032972982968847733",
            "extra": "mean: 31.323067859996176 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.0098030207995758,
            "unit": "iter/sec",
            "range": "stddev: 0.003590309989729707",
            "extra": "mean: 990.2921455000069 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.2236727115782804,
            "unit": "iter/sec",
            "range": "stddev: 0.023356689495252093",
            "extra": "mean: 449.7064674999933 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 140.215626675771,
            "unit": "iter/sec",
            "range": "stddev: 0.001768111203746596",
            "extra": "mean: 7.1318726999834325 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 110.94738482249176,
            "unit": "iter/sec",
            "range": "stddev: 0.0024598583225521045",
            "extra": "mean: 9.013281400007145 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49326130+cbueth@users.noreply.github.com",
            "name": "Carlson Büth",
            "username": "cbueth"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "4869dcec08e10d9b9e23b715f02126f5cb8698ad",
          "message": "perf: vectorize stretch snapping (#1864)",
          "timestamp": "2026-12-30T13:42:43+01:00",
          "tree_id": "c40b5f42d25a97ac481eba00aba6d76cc817cbc7",
          "url": "https://github.com/pymovements/pymovements/commit/4869dcec08e10d9b9e23b715f02126f5cb8698ad"
        },
        "date": 1798635304378,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 29.290058911527424,
            "unit": "iter/sec",
            "range": "stddev: 0.005904428900572962",
            "extra": "mean: 34.141276500008644 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.363189198226191,
            "unit": "iter/sec",
            "range": "stddev: 0.01637977356576379",
            "extra": "mean: 135.81071640002165 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 14.18054248938551,
            "unit": "iter/sec",
            "range": "stddev: 0.00752726918642637",
            "extra": "mean: 70.5191639000077 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.376388575633631,
            "unit": "iter/sec",
            "range": "stddev: 0.036758971249863",
            "extra": "mean: 296.17444130000194 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 7.950054829936483,
            "unit": "iter/sec",
            "range": "stddev: 0.027429466961910495",
            "extra": "mean: 125.78529600002639 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 8.437034015232122,
            "unit": "iter/sec",
            "range": "stddev: 0.014827134578289393",
            "extra": "mean: 118.52506439995523 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 339.37914657471583,
            "unit": "iter/sec",
            "range": "stddev: 0.00007846985064280736",
            "extra": "mean: 2.9465570000184016 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 333.69761990142564,
            "unit": "iter/sec",
            "range": "stddev: 0.00011010426949399522",
            "extra": "mean: 2.996725000002698 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 280.9929932687903,
            "unit": "iter/sec",
            "range": "stddev: 0.00006719162865483652",
            "extra": "mean: 3.5588076000294677 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 241.05772271698964,
            "unit": "iter/sec",
            "range": "stddev: 0.00013245481076124197",
            "extra": "mean: 4.148384000018268 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 383.2639663838785,
            "unit": "iter/sec",
            "range": "stddev: 0.00004757762623011454",
            "extra": "mean: 2.6091678000284446 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 388.54555276515595,
            "unit": "iter/sec",
            "range": "stddev: 0.00011120851859886829",
            "extra": "mean: 2.573700800030565 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 154.15858824309052,
            "unit": "iter/sec",
            "range": "stddev: 0.00004689431896139796",
            "extra": "mean: 6.486826399986967 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 167.0804804616613,
            "unit": "iter/sec",
            "range": "stddev: 0.00024496513727978306",
            "extra": "mean: 5.98513960001128 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 151.0017410198989,
            "unit": "iter/sec",
            "range": "stddev: 0.0001413013270391013",
            "extra": "mean: 6.622440199998891 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 135.82897523811678,
            "unit": "iter/sec",
            "range": "stddev: 0.00017822984932742758",
            "extra": "mean: 7.362199399995006 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 79.60501012914689,
            "unit": "iter/sec",
            "range": "stddev: 0.0005131742446272209",
            "extra": "mean: 12.562023400005273 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 88.94971784543307,
            "unit": "iter/sec",
            "range": "stddev: 0.0009956399770841503",
            "extra": "mean: 11.242306599979202 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 156.20274866858932,
            "unit": "iter/sec",
            "range": "stddev: 0.0000965863872133516",
            "extra": "mean: 6.401935999997477 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 117.79765966692726,
            "unit": "iter/sec",
            "range": "stddev: 0.00011763792918567114",
            "extra": "mean: 8.489132999989124 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 36.43465983715286,
            "unit": "iter/sec",
            "range": "stddev: 0.00021270752026306453",
            "extra": "mean: 27.446393200034436 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 35.72822891081279,
            "unit": "iter/sec",
            "range": "stddev: 0.0007490426230949115",
            "extra": "mean: 27.989072800005488 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 25.048314441301887,
            "unit": "iter/sec",
            "range": "stddev: 0.001628764150368679",
            "extra": "mean: 39.922846000013124 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 20.801322351722288,
            "unit": "iter/sec",
            "range": "stddev: 0.00161327567686851",
            "extra": "mean: 48.073866799973075 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 137.0329075756644,
            "unit": "iter/sec",
            "range": "stddev: 0.0005625270812844544",
            "extra": "mean: 7.297517200004222 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 140.54466510809428,
            "unit": "iter/sec",
            "range": "stddev: 0.0003332106381678566",
            "extra": "mean: 7.115175800026918 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 121.95278407670709,
            "unit": "iter/sec",
            "range": "stddev: 0.00022253406023501758",
            "extra": "mean: 8.19989480003187 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 124.08008575441121,
            "unit": "iter/sec",
            "range": "stddev: 0.00016294518921265683",
            "extra": "mean: 8.059310999988156 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 1.716167783911201,
            "unit": "iter/sec",
            "range": "stddev: 0.034849226925001704",
            "extra": "mean: 582.6936092000096 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 0.8318488185658901,
            "unit": "iter/sec",
            "range": "stddev: 0.027153418595924822",
            "extra": "mean: 1.2021415162000266 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.5312086122654356,
            "unit": "iter/sec",
            "range": "stddev: 0.014196590011893467",
            "extra": "mean: 1.8824995998000076 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.3379277667869774,
            "unit": "iter/sec",
            "range": "stddev: 0.04299293836789726",
            "extra": "mean: 2.9592122881999785 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.11519953421698563,
            "unit": "iter/sec",
            "range": "stddev: 0.056657710456249157",
            "extra": "mean: 8.680590653400008 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.12025727893918778,
            "unit": "iter/sec",
            "range": "stddev: 0.025814300731864064",
            "extra": "mean: 8.315504964199999 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.11877040190515153,
            "unit": "iter/sec",
            "range": "stddev: 0.025153688111465507",
            "extra": "mean: 8.419606096799999 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 2.9376398080067996,
            "unit": "iter/sec",
            "range": "stddev: 0.052448824758173494",
            "extra": "mean: 340.4093304000071 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.3299047013974854,
            "unit": "iter/sec",
            "range": "stddev: 0.07323052253596217",
            "extra": "mean: 300.30889459999344 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.859742353136931,
            "unit": "iter/sec",
            "range": "stddev: 0.07219192224621665",
            "extra": "mean: 349.6818512000118 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 33.57101590213167,
            "unit": "iter/sec",
            "range": "stddev: 0.007471898761528303",
            "extra": "mean: 29.7876001999839 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 39.49224317449141,
            "unit": "iter/sec",
            "range": "stddev: 0.004601921930855197",
            "extra": "mean: 25.321428200004448 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 34.84100682817549,
            "unit": "iter/sec",
            "range": "stddev: 0.006127309866961614",
            "extra": "mean: 28.701811199994154 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 40.696716058256605,
            "unit": "iter/sec",
            "range": "stddev: 0.003752702607427614",
            "extra": "mean: 24.57200720000401 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 3.979961267542529,
            "unit": "iter/sec",
            "range": "stddev: 0.013794878325544348",
            "extra": "mean: 251.2587265999855 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 6.861953659140649,
            "unit": "iter/sec",
            "range": "stddev: 0.012582690002534206",
            "extra": "mean: 145.73109200000545 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 3.982707977275025,
            "unit": "iter/sec",
            "range": "stddev: 0.009764331413302213",
            "extra": "mean: 251.08544380002513 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 6.929103735980047,
            "unit": "iter/sec",
            "range": "stddev: 0.012998754454648783",
            "extra": "mean: 144.31880920001277 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.106470342255635,
            "unit": "iter/sec",
            "range": "stddev: 0.009785063994776234",
            "extra": "mean: 243.51813519995176 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 6.826702057457124,
            "unit": "iter/sec",
            "range": "stddev: 0.006920302393398192",
            "extra": "mean: 146.4836155999592 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 30.71088994361106,
            "unit": "iter/sec",
            "range": "stddev: 0.0011405504634828321",
            "extra": "mean: 32.56173956001021 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 0.9431333424542978,
            "unit": "iter/sec",
            "range": "stddev: 0.016361390009889024",
            "extra": "mean: 1.0602954587499993 sec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.4853950741683213,
            "unit": "iter/sec",
            "range": "stddev: 0.005764446875629365",
            "extra": "mean: 402.3505198000066 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 155.0870073783679,
            "unit": "iter/sec",
            "range": "stddev: 0.001627579781657089",
            "extra": "mean: 6.447993399990537 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 108.21331250584734,
            "unit": "iter/sec",
            "range": "stddev: 0.0023302259010937044",
            "extra": "mean: 9.241007199977957 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49326130+cbueth@users.noreply.github.com",
            "name": "Carlson Büth",
            "username": "cbueth"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "193363a42a74bb6fef03115c2f8b0155c585de52",
          "message": "perf: materialize ensemble UDF results once (#1866)",
          "timestamp": "2026-12-30T14:09:20+01:00",
          "tree_id": "87197cf40299f2423c3dd7d083bc6e0d5cc4e94a",
          "url": "https://github.com/pymovements/pymovements/commit/193363a42a74bb6fef03115c2f8b0155c585de52"
        },
        "date": 1798636741399,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 32.91016662216448,
            "unit": "iter/sec",
            "range": "stddev: 0.006154265120145286",
            "extra": "mean: 30.38574710000148 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 8.04950063598593,
            "unit": "iter/sec",
            "range": "stddev: 0.014629706118014604",
            "extra": "mean: 124.23130890001062 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 16.998837956039136,
            "unit": "iter/sec",
            "range": "stddev: 0.008667288134616535",
            "extra": "mean: 58.82755059999454 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.79561094770982,
            "unit": "iter/sec",
            "range": "stddev: 0.03037840182298371",
            "extra": "mean: 263.4621971999991 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.537707380494608,
            "unit": "iter/sec",
            "range": "stddev: 0.028742121799159328",
            "extra": "mean: 104.84699939999018 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.340953473940617,
            "unit": "iter/sec",
            "range": "stddev: 0.012634522125336233",
            "extra": "mean: 107.0554523999931 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 473.2403409730309,
            "unit": "iter/sec",
            "range": "stddev: 0.00007196088799822021",
            "extra": "mean: 2.113091200010331 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 447.9797412843034,
            "unit": "iter/sec",
            "range": "stddev: 0.0000752866690762951",
            "extra": "mean: 2.23224379998328 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 377.99294816337095,
            "unit": "iter/sec",
            "range": "stddev: 0.00005308391712146582",
            "extra": "mean: 2.6455520000013166 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 305.8999785374415,
            "unit": "iter/sec",
            "range": "stddev: 0.00020363729874899755",
            "extra": "mean: 3.269042400006583 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 503.95971225190243,
            "unit": "iter/sec",
            "range": "stddev: 0.000023684583637047693",
            "extra": "mean: 1.9842855999968378 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 483.9738355983579,
            "unit": "iter/sec",
            "range": "stddev: 0.0000640936095325277",
            "extra": "mean: 2.066227400007392 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 196.10273273067332,
            "unit": "iter/sec",
            "range": "stddev: 0.00003535675514251282",
            "extra": "mean: 5.099368000003324 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 201.25936032106333,
            "unit": "iter/sec",
            "range": "stddev: 0.00006536760932758656",
            "extra": "mean: 4.968713000005209 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 185.55257240642132,
            "unit": "iter/sec",
            "range": "stddev: 0.00007575948712258899",
            "extra": "mean: 5.3893081999945025 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 180.53703195563085,
            "unit": "iter/sec",
            "range": "stddev: 0.00013366986333240868",
            "extra": "mean: 5.5390297999679206 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 61.757766598001425,
            "unit": "iter/sec",
            "range": "stddev: 0.010622386005254243",
            "extra": "mean: 16.1922954000147 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 149.68732413650193,
            "unit": "iter/sec",
            "range": "stddev: 0.00045316325854555733",
            "extra": "mean: 6.680592399982288 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 207.48281803672168,
            "unit": "iter/sec",
            "range": "stddev: 0.00015530260558848332",
            "extra": "mean: 4.819676199997502 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 147.18514734665425,
            "unit": "iter/sec",
            "range": "stddev: 0.0009461068645577651",
            "extra": "mean: 6.794163799997932 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 57.45579224937236,
            "unit": "iter/sec",
            "range": "stddev: 0.0001865207472396389",
            "extra": "mean: 17.40468560001318 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 53.371473869435945,
            "unit": "iter/sec",
            "range": "stddev: 0.00017764891422022058",
            "extra": "mean: 18.736600800014003 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 40.91903263446509,
            "unit": "iter/sec",
            "range": "stddev: 0.002320080062551351",
            "extra": "mean: 24.438505399996302 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 30.678404003136457,
            "unit": "iter/sec",
            "range": "stddev: 0.0027025631203653647",
            "extra": "mean: 32.59621980001839 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 175.72673284036875,
            "unit": "iter/sec",
            "range": "stddev: 0.00040076612388280537",
            "extra": "mean: 5.69065380000211 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 139.33448055750375,
            "unit": "iter/sec",
            "range": "stddev: 0.00211740100505196",
            "extra": "mean: 7.176974400010749 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 120.53565175767983,
            "unit": "iter/sec",
            "range": "stddev: 0.0021250417184850417",
            "extra": "mean: 8.296300600011364 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 143.86780183360256,
            "unit": "iter/sec",
            "range": "stddev: 0.0007837882098482254",
            "extra": "mean: 6.950825599994914 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 9.319757168507552,
            "unit": "iter/sec",
            "range": "stddev: 0.0038790116883393564",
            "extra": "mean: 107.29893300000413 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 8.035038101386437,
            "unit": "iter/sec",
            "range": "stddev: 0.009381673137607387",
            "extra": "mean: 124.45491700001412 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6739069778525101,
            "unit": "iter/sec",
            "range": "stddev: 0.009195220752160834",
            "extra": "mean: 1.4838843236000117 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.41436891657597197,
            "unit": "iter/sec",
            "range": "stddev: 0.011602581850702107",
            "extra": "mean: 2.4133084311999937 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.153109071540229,
            "unit": "iter/sec",
            "range": "stddev: 0.037016232526574884",
            "extra": "mean: 6.531291646799991 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.15669488473801516,
            "unit": "iter/sec",
            "range": "stddev: 0.05057114108776449",
            "extra": "mean: 6.381829257999982 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.15499315151569518,
            "unit": "iter/sec",
            "range": "stddev: 0.03297821364838456",
            "extra": "mean: 6.451897972400002 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.3029435224927917,
            "unit": "iter/sec",
            "range": "stddev: 0.04605230048443536",
            "extra": "mean: 302.7602480000269 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.485986735258117,
            "unit": "iter/sec",
            "range": "stddev: 0.05348162874273338",
            "extra": "mean: 286.8628242000341 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.200748049131288,
            "unit": "iter/sec",
            "range": "stddev: 0.04583916527627805",
            "extra": "mean: 312.4269653999818 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 42.56229511152063,
            "unit": "iter/sec",
            "range": "stddev: 0.00401873089856477",
            "extra": "mean: 23.494973599986224 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 47.83305315439797,
            "unit": "iter/sec",
            "range": "stddev: 0.0033670695335813673",
            "extra": "mean: 20.906045800006723 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 48.78192603879113,
            "unit": "iter/sec",
            "range": "stddev: 0.004258476852499733",
            "extra": "mean: 20.499395600018033 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 50.74322588083326,
            "unit": "iter/sec",
            "range": "stddev: 0.0038737598422217364",
            "extra": "mean: 19.707063999999264 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.774704886257325,
            "unit": "iter/sec",
            "range": "stddev: 0.015430744424161867",
            "extra": "mean: 209.43702780002695 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 7.600322127795881,
            "unit": "iter/sec",
            "range": "stddev: 0.0077700595442610956",
            "extra": "mean: 131.57337060001737 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.7207436672096295,
            "unit": "iter/sec",
            "range": "stddev: 0.024193814707380423",
            "extra": "mean: 211.83103139999275 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.799099124812707,
            "unit": "iter/sec",
            "range": "stddev: 0.012665083933409206",
            "extra": "mean: 128.21993719999227 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.952379660423463,
            "unit": "iter/sec",
            "range": "stddev: 0.012754541134722335",
            "extra": "mean: 201.92312959998162 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 8.270945207653485,
            "unit": "iter/sec",
            "range": "stddev: 0.003384621569972121",
            "extra": "mean: 120.90516560001561 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 41.26214797246268,
            "unit": "iter/sec",
            "range": "stddev: 0.00033338268778975",
            "extra": "mean: 24.235287040010007 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.3020001850246348,
            "unit": "iter/sec",
            "range": "stddev: 0.001726373650368493",
            "extra": "mean: 768.0490460000044 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.8697653758401707,
            "unit": "iter/sec",
            "range": "stddev: 0.006710427998013926",
            "extra": "mean: 348.4605426000144 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 174.44543577907572,
            "unit": "iter/sec",
            "range": "stddev: 0.0013485594331535118",
            "extra": "mean: 5.732451500000479 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 128.94314420999612,
            "unit": "iter/sec",
            "range": "stddev: 0.0022930422779989692",
            "extra": "mean: 7.755356099983146 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "0e9501f2f6a2bc48e29d1813e6195d33b2f6b318",
          "message": "ci: cap NumPy below 2.6 in the gan tox env (#1938)",
          "timestamp": "2026-12-30T15:11:56+01:00",
          "tree_id": "e5d54991b2fab34950329492f8e5adf71126bc9e",
          "url": "https://github.com/pymovements/pymovements/commit/0e9501f2f6a2bc48e29d1813e6195d33b2f6b318"
        },
        "date": 1798640507456,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 33.21216053694675,
            "unit": "iter/sec",
            "range": "stddev: 0.005122437717213387",
            "extra": "mean: 30.10945339998443 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 7.996401312348692,
            "unit": "iter/sec",
            "range": "stddev: 0.0174492856093485",
            "extra": "mean: 125.05625479998345 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 16.006999002691597,
            "unit": "iter/sec",
            "range": "stddev: 0.00857144315132866",
            "extra": "mean: 62.47267209998881 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 3.6550516122196366,
            "unit": "iter/sec",
            "range": "stddev: 0.03251044657956153",
            "extra": "mean: 273.5939478000205 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 9.81144417602029,
            "unit": "iter/sec",
            "range": "stddev: 0.03311680388278938",
            "extra": "mean: 101.9217948000005 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 9.071545728108937,
            "unit": "iter/sec",
            "range": "stddev: 0.017989836217814244",
            "extra": "mean: 110.23479680000037 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 409.2242752882003,
            "unit": "iter/sec",
            "range": "stddev: 0.0003011242686356419",
            "extra": "mean: 2.4436477999643103 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 414.06502709133747,
            "unit": "iter/sec",
            "range": "stddev: 0.00015221066382056756",
            "extra": "mean: 2.4150795999958063 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 345.6317640587979,
            "unit": "iter/sec",
            "range": "stddev: 0.00020797621166079866",
            "extra": "mean: 2.893252599983498 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 285.5395518229174,
            "unit": "iter/sec",
            "range": "stddev: 0.00014275842930092488",
            "extra": "mean: 3.5021418000269477 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 490.37713335682554,
            "unit": "iter/sec",
            "range": "stddev: 0.000057351962548245035",
            "extra": "mean: 2.0392468000181907 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 474.6110159287622,
            "unit": "iter/sec",
            "range": "stddev: 0.00011581607948752431",
            "extra": "mean: 2.106988600007753 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 179.15811380726507,
            "unit": "iter/sec",
            "range": "stddev: 0.0001398150976077669",
            "extra": "mean: 5.5816618000108065 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 197.10465094066097,
            "unit": "iter/sec",
            "range": "stddev: 0.00004903884042075457",
            "extra": "mean: 5.0734469999952125 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 143.2577406168521,
            "unit": "iter/sec",
            "range": "stddev: 0.0006842141889106483",
            "extra": "mean: 6.980425599999762 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 157.3476473538852,
            "unit": "iter/sec",
            "range": "stddev: 0.0003470234522167786",
            "extra": "mean: 6.355353999992985 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 75.18400608833653,
            "unit": "iter/sec",
            "range": "stddev: 0.007629881515044729",
            "extra": "mean: 13.30070120000073 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 147.96966822958433,
            "unit": "iter/sec",
            "range": "stddev: 0.00006967833115903142",
            "extra": "mean: 6.758141800037265 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 187.50743701358212,
            "unit": "iter/sec",
            "range": "stddev: 0.0003681856986559743",
            "extra": "mean: 5.333121800003937 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 139.3916940889424,
            "unit": "iter/sec",
            "range": "stddev: 0.0002069779288129519",
            "extra": "mean: 7.17402860002494 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 55.49362959763044,
            "unit": "iter/sec",
            "range": "stddev: 0.00032397293428115993",
            "extra": "mean: 18.020086400019864 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 51.29370573817753,
            "unit": "iter/sec",
            "range": "stddev: 0.00035577624536517363",
            "extra": "mean: 19.495569399964552 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 41.12905643127815,
            "unit": "iter/sec",
            "range": "stddev: 0.00023195195315700532",
            "extra": "mean: 24.31371120003405 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 32.45208759184282,
            "unit": "iter/sec",
            "range": "stddev: 0.0003593821026823587",
            "extra": "mean: 30.814658600002076 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 187.13099405346844,
            "unit": "iter/sec",
            "range": "stddev: 0.00007595800705613261",
            "extra": "mean: 5.343850200006273 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 171.20274033928155,
            "unit": "iter/sec",
            "range": "stddev: 0.0004901376245775738",
            "extra": "mean: 5.841028000008919 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 146.83350751278132,
            "unit": "iter/sec",
            "range": "stddev: 0.00007847846325784662",
            "extra": "mean: 6.8104345999699945 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 149.28402485902336,
            "unit": "iter/sec",
            "range": "stddev: 0.00006077991141791717",
            "extra": "mean: 6.698640400031763 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 9.406422052925421,
            "unit": "iter/sec",
            "range": "stddev: 0.005806100986824835",
            "extra": "mean: 106.31034779999027 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 8.120328034226363,
            "unit": "iter/sec",
            "range": "stddev: 0.011159220379550952",
            "extra": "mean: 123.14773440002682 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.6684782912337294,
            "unit": "iter/sec",
            "range": "stddev: 0.015357746675299953",
            "extra": "mean: 1.4959348914000201 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.43093360658799146,
            "unit": "iter/sec",
            "range": "stddev: 0.026541003250342095",
            "extra": "mean: 2.320543082999984 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.15146359415222635,
            "unit": "iter/sec",
            "range": "stddev: 0.04935104678240613",
            "extra": "mean: 6.602246603200001 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.15595710796026338,
            "unit": "iter/sec",
            "range": "stddev: 0.05607104305949141",
            "extra": "mean: 6.412019388399995 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.1535044888213208,
            "unit": "iter/sec",
            "range": "stddev: 0.040247123700818635",
            "extra": "mean: 6.514467476999971 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 3.0152160023157824,
            "unit": "iter/sec",
            "range": "stddev: 0.04818169879458647",
            "extra": "mean: 331.651198200052 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 3.4329634835842433,
            "unit": "iter/sec",
            "range": "stddev: 0.0474348964597095",
            "extra": "mean: 291.2935150000294 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 2.8182970704419263,
            "unit": "iter/sec",
            "range": "stddev: 0.04065527729410196",
            "extra": "mean: 354.82419880002 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 40.15930941021101,
            "unit": "iter/sec",
            "range": "stddev: 0.0032535548330337454",
            "extra": "mean: 24.900826600014625 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 46.12180044305783,
            "unit": "iter/sec",
            "range": "stddev: 0.003761551404562343",
            "extra": "mean: 21.681720800006588 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 52.23222291697479,
            "unit": "iter/sec",
            "range": "stddev: 0.004349501890561725",
            "extra": "mean: 19.14526980001483 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 49.179950392599565,
            "unit": "iter/sec",
            "range": "stddev: 0.0030737057941293048",
            "extra": "mean: 20.333489399990867 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 4.956571767231683,
            "unit": "iter/sec",
            "range": "stddev: 0.015852568231184905",
            "extra": "mean: 201.7523495999967 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 7.473047266819725,
            "unit": "iter/sec",
            "range": "stddev: 0.007962606466909085",
            "extra": "mean: 133.81422119996387 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 4.794758833008207,
            "unit": "iter/sec",
            "range": "stddev: 0.005345999032292819",
            "extra": "mean: 208.56106320004528 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 7.758064822974945,
            "unit": "iter/sec",
            "range": "stddev: 0.007457424448779247",
            "extra": "mean: 128.89812379996783 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 4.855769859357699,
            "unit": "iter/sec",
            "range": "stddev: 0.008948024623793724",
            "extra": "mean: 205.9405674000118 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 7.446388157273818,
            "unit": "iter/sec",
            "range": "stddev: 0.01047966195352204",
            "extra": "mean: 134.29329479999979 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 40.42857625377172,
            "unit": "iter/sec",
            "range": "stddev: 0.0008198230174945022",
            "extra": "mean: 24.734979380004916 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.28539270909518,
            "unit": "iter/sec",
            "range": "stddev: 0.004441608114783782",
            "extra": "mean: 777.972360450002 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 2.6854887560666754,
            "unit": "iter/sec",
            "range": "stddev: 0.014566439742167156",
            "extra": "mean: 372.3716950000039 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 169.62427798397704,
            "unit": "iter/sec",
            "range": "stddev: 0.0013913930362037816",
            "extra": "mean: 5.895382499988955 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 128.5554616156513,
            "unit": "iter/sec",
            "range": "stddev: 0.002193998378081228",
            "extra": "mean: 7.7787438000086695 msec\nrounds: 10"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "daniel@krakowczyk.tech",
            "name": "Daniel G. Krakowczyk",
            "username": "dkrako"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "915b46d114881cc9b0b8c460b58e6f2e600c0fdf",
          "message": "docs: rework pull request template (#1814)",
          "timestamp": "2026-12-30T16:44:51+01:00",
          "tree_id": "fcf09ce501557673642299887906770edaa1ddb5",
          "url": "https://github.com/pymovements/pymovements/commit/915b46d114881cc9b0b8c460b58e6f2e600c0fdf"
        },
        "date": 1798645915406,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-100]",
            "value": 44.20513454570682,
            "unit": "iter/sec",
            "range": "stddev: 0.00469235837770896",
            "extra": "mean: 22.621806500012553 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[False-400]",
            "value": 11.220391490678837,
            "unit": "iter/sec",
            "range": "stddev: 0.012252091518952062",
            "extra": "mean: 89.12345000000528 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-100]",
            "value": 18.425122392011836,
            "unit": "iter/sec",
            "range": "stddev: 0.005487495452424119",
            "extra": "mean: 54.27372359998799 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/event_properties_test.py::test_event_properties_benchmark[True-400]",
            "value": 4.06898779848551,
            "unit": "iter/sec",
            "range": "stddev: 0.02400005008669129",
            "extra": "mean: 245.76136609999253 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_benchmark",
            "value": 10.563191780788962,
            "unit": "iter/sec",
            "range": "stddev: 0.023092406176600234",
            "extra": "mean: 94.66835599999968 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/events_map_to_aois_test.py::test_events_map_to_aois_keyed_benchmark",
            "value": 10.339343862056166,
            "unit": "iter/sec",
            "range": "stddev: 0.012328676174404354",
            "extra": "mean: 96.7179361999797 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-4]",
            "value": 585.250516485767,
            "unit": "iter/sec",
            "range": "stddev: 0.00034090597483289975",
            "extra": "mean: 1.7086699999936172 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[attach-8]",
            "value": 623.4188539368818,
            "unit": "iter/sec",
            "range": "stddev: 0.000016236271693673207",
            "extra": "mean: 1.6040579999867077 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-4]",
            "value": 525.6970716889338,
            "unit": "iter/sec",
            "range": "stddev: 0.00008048683713481115",
            "extra": "mean: 1.902236199998697 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[chain-8]",
            "value": 438.1667419031812,
            "unit": "iter/sec",
            "range": "stddev: 0.00003901485190107644",
            "extra": "mean: 2.28223619998289 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-4]",
            "value": 672.2814718847841,
            "unit": "iter/sec",
            "range": "stddev: 0.00010844389405198761",
            "extra": "mean: 1.4874721999944995 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[segment-8]",
            "value": 707.079263449011,
            "unit": "iter/sec",
            "range": "stddev: 0.00006940589849358542",
            "extra": "mean: 1.4142685999900095 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-4]",
            "value": 288.49028762782126,
            "unit": "iter/sec",
            "range": "stddev: 0.00004815243590134733",
            "extra": "mean: 3.4663212000054955 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[slice-8]",
            "value": 296.4148798130826,
            "unit": "iter/sec",
            "range": "stddev: 0.00006272254242049928",
            "extra": "mean: 3.373649800005296 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-4]",
            "value": 254.6157247814861,
            "unit": "iter/sec",
            "range": "stddev: 0.0001195400661077447",
            "extra": "mean: 3.927487200007818 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[compare-8]",
            "value": 210.95778886564082,
            "unit": "iter/sec",
            "range": "stddev: 0.0006146897414893946",
            "extra": "mean: 4.740284799993333 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-4]",
            "value": 78.62998881729835,
            "unit": "iter/sec",
            "range": "stddev: 0.00567325285271421",
            "extra": "mean: 12.717793999991045 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[stretch-8]",
            "value": 187.34999354420773,
            "unit": "iter/sec",
            "range": "stddev: 0.0005065727443097613",
            "extra": "mean: 5.33760359999178 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-4]",
            "value": 279.09775510469757,
            "unit": "iter/sec",
            "range": "stddev: 0.000027878439528496244",
            "extra": "mean: 3.582974000005379 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[warp-8]",
            "value": 204.92077066328068,
            "unit": "iter/sec",
            "range": "stddev: 0.00023890791169658455",
            "extra": "mean: 4.879934799987495 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-4]",
            "value": 88.69091971894622,
            "unit": "iter/sec",
            "range": "stddev: 0.00042086309441490916",
            "extra": "mean: 11.27511140000479 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[regress-8]",
            "value": 81.56011848529695,
            "unit": "iter/sec",
            "range": "stddev: 0.0002979513143845054",
            "extra": "mean: 12.260894400003508 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-4]",
            "value": 57.42133816433326,
            "unit": "iter/sec",
            "range": "stddev: 0.002469286882286799",
            "extra": "mean: 17.415128799996182 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[cluster-8]",
            "value": 48.480349038346084,
            "unit": "iter/sec",
            "range": "stddev: 0.0029241950937534144",
            "extra": "mean: 20.626914199999646 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-4]",
            "value": 274.5845878418708,
            "unit": "iter/sec",
            "range": "stddev: 0.00004968528265165291",
            "extra": "mean: 3.641864999997324 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[split-8]",
            "value": 258.6701179456307,
            "unit": "iter/sec",
            "range": "stddev: 0.0001782933971831102",
            "extra": "mean: 3.8659278000181985 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-4]",
            "value": 212.69755934215274,
            "unit": "iter/sec",
            "range": "stddev: 0.00005872133200018649",
            "extra": "mean: 4.701511400003255 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[merge-8]",
            "value": 211.27668160394506,
            "unit": "iter/sec",
            "range": "stddev: 0.00006661845823006645",
            "extra": "mean: 4.733129999999619 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-4]",
            "value": 13.465362396583313,
            "unit": "iter/sec",
            "range": "stddev: 0.006410482581423989",
            "extra": "mean: 74.26461840000229 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/fixation_correction_test.py::test_fixation_correction_benchmark[wisdom_of_the_crowd-8]",
            "value": 12.529953543095127,
            "unit": "iter/sec",
            "range": "stddev: 0.006782222850797817",
            "extra": "mean: 79.8087555999814 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[monocular]",
            "value": 0.8857388532149639,
            "unit": "iter/sec",
            "range": "stddev: 0.024268591718129097",
            "extra": "mean: 1.1290009424000118 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/from_asc_test.py::test_from_asc_benchmark[binocular]",
            "value": 0.5592239130619727,
            "unit": "iter/sec",
            "range": "stddev: 0.03308479449301723",
            "extra": "mean: 1.78819248719999 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_benchmark",
            "value": 0.22239207595925697,
            "unit": "iter/sec",
            "range": "stddev: 0.09368229123040164",
            "extra": "mean: 4.496563088799997 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_empty_events_benchmark",
            "value": 0.23445998771210125,
            "unit": "iter/sec",
            "range": "stddev: 0.05987393676362092",
            "extra": "mean: 4.2651200733999985 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_detect_test.py::test_gaze_detect_fill_after_ivt_benchmark",
            "value": 0.22888676902783095,
            "unit": "iter/sec",
            "range": "stddev: 0.03403767238743254",
            "extra": "mean: 4.368972502200018 sec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[list]",
            "value": 4.113862373681462,
            "unit": "iter/sec",
            "range": "stddev: 0.043438732808087833",
            "extra": "mean: 243.08056739999984 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_direct]",
            "value": 4.258273705940246,
            "unit": "iter/sec",
            "range": "stddev: 0.0404689939163098",
            "extra": "mean: 234.8369477999995 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_map_to_aois_test.py::test_gaze_map_to_aois_benchmark[flat_average_lr]",
            "value": 3.9335720753539265,
            "unit": "iter/sec",
            "range": "stddev: 0.0438128526857389",
            "extra": "mean: 254.2218576000096 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-location]",
            "value": 52.45439572866914,
            "unit": "iter/sec",
            "range": "stddev: 0.0032487612894271955",
            "extra": "mean: 19.06417920001786 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[many_short_trials-data_loss]",
            "value": 59.79761711758189,
            "unit": "iter/sec",
            "range": "stddev: 0.0022411237640137856",
            "extra": "mean: 16.723074399999405 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-location]",
            "value": 57.472916548973316,
            "unit": "iter/sec",
            "range": "stddev: 0.0037188725105661196",
            "extra": "mean: 17.399499800012563 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_measure_samples_test.py::test_gaze_measure_samples_benchmark[few_long_trials-data_loss]",
            "value": 66.93123692208223,
            "unit": "iter/sec",
            "range": "stddev: 0.002391481475975588",
            "extra": "mean: 14.940706999993836 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-pix2deg]",
            "value": 5.46148517508845,
            "unit": "iter/sec",
            "range": "stddev: 0.020991332282260855",
            "extra": "mean: 183.10037799998327 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[1_trial-deg2pix]",
            "value": 10.13768965483181,
            "unit": "iter/sec",
            "range": "stddev: 0.003807307680821782",
            "extra": "mean: 98.64180440001746 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-pix2deg]",
            "value": 6.164897329830736,
            "unit": "iter/sec",
            "range": "stddev: 0.0036587882828344994",
            "extra": "mean: 162.20870299999888 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[200_trials-deg2pix]",
            "value": 9.178572148235839,
            "unit": "iter/sec",
            "range": "stddev: 0.006013525487501785",
            "extra": "mean: 108.94940780001434 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-pix2deg]",
            "value": 5.800677114432373,
            "unit": "iter/sec",
            "range": "stddev: 0.00699441342509825",
            "extra": "mean: 172.39366719998088 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/gaze_transform_test.py::test_gaze_element_wise_transform_benchmark[2660_trials-deg2pix]",
            "value": 9.338522441459219,
            "unit": "iter/sec",
            "range": "stddev: 0.007814965209933066",
            "extra": "mean: 107.08332140001176 msec\nrounds: 5"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_viterbi_only",
            "value": 53.250627866161345,
            "unit": "iter/sec",
            "range": "stddev: 0.0008584822832278926",
            "extra": "mean: 18.77912130000368 msec\nrounds: 50"
          },
          {
            "name": "tests/benchmark/ihmm_test.py::test_ihmm_benchmark_with_reestimation",
            "value": 1.7265516015025004,
            "unit": "iter/sec",
            "range": "stddev: 0.009988528581313983",
            "extra": "mean: 579.1891763499962 msec\nrounds: 20"
          },
          {
            "name": "tests/benchmark/import_test.py::test_import_pymovements_subprocess",
            "value": 3.081990043041806,
            "unit": "iter/sec",
            "range": "stddev: 0.01746916709026572",
            "extra": "mean: 324.4656816000088 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_null_ratio_benchmark",
            "value": 218.8096714485341,
            "unit": "iter/sec",
            "range": "stddev: 0.0012369259297601598",
            "extra": "mean: 4.5701819000044 msec\nrounds: 10"
          },
          {
            "name": "tests/benchmark/sample_measures_test.py::test_data_loss_benchmark",
            "value": 172.3018652177806,
            "unit": "iter/sec",
            "range": "stddev: 0.0016598680779656534",
            "extra": "mean: 5.803767699995888 msec\nrounds: 10"
          }
        ]
      }
    ]
  }
}