-- Example Sach AG: from the Data Vault to the shared interface claims-fraud-features@1.
-- amount_vs_median is computed per line (motor, household), as the interface prescribes.
CREATE OR REPLACE TABLE product_raw AS
WITH p AS (
    SELECT * FROM sat_police_details
    QUALIFY ROW_NUMBER() OVER (PARTITION BY hk_police ORDER BY load_dts DESC) = 1
), s AS (
    SELECT * FROM sat_schaden_details
    QUALIFY ROW_NUMBER() OVER (PARTITION BY hk_schaden ORDER BY load_dts DESC) = 1
), claims AS (
    SELECT k.hk_schaden, k.hk_police, s.schadentag, s.gemeldet_am, s.schadenhoehe, s.beschreibung,
           s.betrug, p.beginn, p.sparte, p.meldeweg, p.kunde AS holder_name
    FROM link_schaden_police k
    JOIN s USING (hk_schaden)
    JOIN p USING (hk_police)
)
SELECT
    c.hk_schaden                                              AS claim_hk,
    DATE_DIFF('day', c.schadentag, c.gemeldet_am)             AS reporting_delay_days,
    DATE_DIFF('day', c.beginn, c.schadentag)                  AS policy_age_days,
    c.schadenhoehe / MEDIAN(c.schadenhoehe) OVER (PARTITION BY c.sparte) AS amount_vs_median,
    (SELECT COUNT(*) FROM claims o
      WHERE o.hk_police = c.hk_police AND o.schadentag < c.schadentag
        AND o.schadentag >= c.schadentag - INTERVAL 3 YEAR)   AS prior_claims_3y,
    CASE c.meldeweg WHEN 'online' THEN 'online' WHEN 'Agentur' THEN 'agent' ELSE 'phone' END AS channel,
    c.beschreibung                                            AS description,
    CASE WHEN c.betrug = 'J' THEN 1 ELSE 0 END                AS is_fraud,
    CASE c.sparte WHEN 'Kfz' THEN 'motor' ELSE 'household' END AS line
    , c.holder_name  -- master data for pseudonymisation, never published
FROM claims c;
