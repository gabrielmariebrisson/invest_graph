# Précisions FF49 à tester par regleur-fino1 (proposées par generaliseur-erreur, 30/11/2026)

À tester après l'entraînement (Fino1 ~5 Go) sur ≤ 20 cas : les fautifs ci-dessous + autant de justes, puis relance des
seuls segments touchés (nouvelle VERSION dans scripts/fino1_segments.py).

Motif : le secteur suit un mot du libellé (Energy, Power, Water, Retail, Software, Electrical, Display) ou le secteur
de la société, pas l'activité décrite. ~30 vrais cas sur 6 875 ; ~40 faux positifs écartés (assureurs santé en 11,
jeux vidéo en 36, médias en 7, eau en 31, pipelines, véhicules électriques en 23, transport en 41).

## Cas fautifs (cik / membre : donné → attendu)
- 2863 GlobalEnergy (Ecolab), 2219 EnergyServices : 31 → 14 / 18
- 804212 DistributionBusinessSegment : 31 → 14 (gaz industriels)
- 89800 PaintStoresGroup, ConsumerGroup, GlobalFinishesGroup : 43 → 14 (peintures)
- 90185 ResearchSpecialties, FineChemicals, ResearchChemicals : 42 → 14
- 6951 Display / DisplayAndGraphics : 8 ou 37/20 → 37
- 1035983 ElectricalServices, 1050915 UndergroundUtility : 17 → 18 ; 1050915 TelecommunicationsSegment : 31 → 18
- 899689 RetailPropertiesSegment, Retail : 43 → 47
- 5272 AircraftLeasing : 26 → 47/48 ; 52988 AerospaceAndTechnology : 25 → 24
- 882835 NetworkSoftware (4), 32604 SoftwareAndControl : 37 → 36
- 6832 MedicalDeviceSegment, 40545 HealthcCare : 11 → 12 ; 98362 Steel : 20 → 19
- 46640 GainOnPropertyDisposal : 2 → pseudo-segment (ajouter à en_main.PSEUDO_SEGMENT : motif « Gain…Disposal »)
- Newell Play : 15 → 6 (la société elle-même est en 15 par son SIC 3089 : fidèle à la SEC, ne pas changer)

## Précisions proposées
- Recreation : + « play products, children's products »
- Rubber and Plastic Products : « tires, plastic and rubber parts only, NOT toys or consumer goods »
- Utilities : + « NOT energy-efficiency services, building services, water-treatment chemicals (Chemicals), nor installers of utility lines (Construction) »
- Chemicals : + « water treatment and cleaning chemicals, industrial gases, paints, solvents, research chemicals (not Wholesale or Retail) »
- Construction : « installation and maintenance work: electrical services, telecom/utility line installation, engineering contractors, homebuilding »
- Construction Materials : « materials only (cement, lumber, bricks), not installation services »
- Real Estate : « owners and managers of properties, including retail or hospitality REITs (not Retail) »
- Electronic Equipment : + « displays and display components »
- Computer Software : « any software, including network software and control software »
- Medical Equipment : « medical devices, dental products (not Healthcare) »
- Steel Works Etc : « steel products and mills (not Fabricated Products) »
- Aircraft : « aerospace systems, space » ; Defense : « weapons only, not aircraft leasing »
- Almost Nothing : « pseudo-segments, gains/losses, non-operating items »
- Règle générale : « Classify by the activity described, never by a word in the segment name (Energy, Power, Water, Play, Retail, Software). »
- Ne pas retomber sur ff49_societe quand `activite` est précise.
