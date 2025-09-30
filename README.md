ECG_DENOISING_PIPELINE_1-

https://github.com/kesju/ECG_DENOISING_PIPELINE_1-

Vėliausia šaka: convert_to_zive_1

Susideda iš trijų dalių:

- ECG_DENOISING_PROJECT
- DENOISING_TEST
- HRV


ECG_DENOISING_PROJECT - pagrindinė dalis, tai triukšmų detektavimo ir valymo projektas, kuris apiforminamas kaip biblioteka ecg_pipeline, kurios funkcijas galima naudoti visur kitur, kur aktyvinta virtuali aplinka .venv.

DENOISING_TEST - jame yra demonstracinis scriptas  cli.ipynb, kuris parodo, kaip reikia naudotis biblioteka ecg_pipeline. Naudojantis pagalbinėmis funkcijomis grafiškai atvaizduojamas išeities signalas (su gaps) ir startinis signalas (su eliminuotais gaps) su atvaizduotais triukšmų intervalais: pertrūkiais (gaps),  išskirtimis (outliers), rspragomis (rdropouts), judesio (motions) 

HRV - jame skriptas test.ipynb demonstruoja, kaip naudojantis ecg_pipeline išvalomas ecg įrašas, iš šio įrašo surandama RR seka ir iš jos apskaičiuojamos HRV charakteristikos. Taip pat atvaizduojamas grafiškai RR seka ir jos histograma

Pagrindinis akcentas: iš ECG ir RR sekos nepašalintos ekstrasistolės, todėl skaičiuojant HRV gali būti netikslumai.

Į ką atkreipti dėmesį:
- siekiant nesipainioti, aplanką su visu projektu -biblioteka, testais, duomenimis ir pan. pridėti prie pavadinimo - project
- aukščiausiai turi būti .venv ir .gitignore
- import .file function - . taškas dedamas tik kai importuojama iš failo, kuris yra įtrauktas į biblioteką, pvz. from .index_map import Interval

