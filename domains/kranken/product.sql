-- Example Kranken AG: from the Data Vault to the shared interface claims-fraud-features@1.
CREATE OR REPLACE TABLE product_raw AS
WITH p AS (
    SELECT * FROM sat_police_details
    QUALIFY ROW_NUMBER() OVER (PARTITION BY hk_police ORDER BY load_dts DESC) = 1
), e AS (
    SELECT * FROM sat_erstattung_details
    QUALIFY ROW_NUMBER() OVER (PARTITION BY hk_erstattung ORDER BY load_dts DESC) = 1
), claims AS (
    SELECT k.hk_erstattung, k.hk_police, e.behandlung, e.eingang, e.rechnungsbetrag, e.notiz,
           e.sius_befund, p.vertragsbeginn, p.kanal, p.versicherte_person AS holder_name
    FROM link_erstattung_police k
    JOIN e USING (hk_erstattung)
    JOIN p USING (hk_police)
)
SELECT
    c.hk_erstattung                                         AS claim_hk,
    DATE_DIFF('day', c.behandlung, c.eingang)               AS reporting_delay_days,
    DATE_DIFF('day', c.vertragsbeginn, c.behandlung)        AS policy_age_days,
    c.rechnungsbetrag / MEDIAN(c.rechnungsbetrag) OVER ()   AS amount_vs_median,
    (SELECT COUNT(*) FROM claims o
      WHERE o.hk_police = c.hk_police AND o.behandlung < c.behandlung
        AND o.behandlung >= c.behandlung - INTERVAL 3 YEAR) AS prior_claims_3y,
    CASE c.kanal WHEN 'App' THEN 'online' WHEN 'Post' THEN 'mail' ELSE 'phone' END AS channel,
    c.notiz                                                 AS description,
    CASE WHEN c.sius_befund = 'Betrug' THEN 1 ELSE 0 END    AS is_fraud
    , c.holder_name  -- master data for pseudonymisation, never published
FROM claims c;
