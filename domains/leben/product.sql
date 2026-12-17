-- Example Leben AG: from the Data Vault to the shared interface claims-fraud-features@1.
CREATE OR REPLACE TABLE product_raw AS
WITH v AS (
    SELECT * FROM sat_vertrag_details
    QUALIFY ROW_NUMBER() OVER (PARTITION BY hk_vertrag ORDER BY load_dts DESC) = 1
), l AS (
    SELECT * FROM sat_leistungsfall_details
    QUALIFY ROW_NUMBER() OVER (PARTITION BY hk_leistungsfall ORDER BY load_dts DESC) = 1
), claims AS (
    SELECT k.hk_leistungsfall, k.hk_vertrag, l.ereignis, l.eingang, l.betrag, l.schilderung,
           l.betrug_bestaetigt, v.beginn, v.vertriebsweg, v.versicherungsnehmer AS holder_name
    FROM link_leistungsfall_vertrag k
    JOIN l USING (hk_leistungsfall)
    JOIN v USING (hk_vertrag)
)
SELECT
    c.hk_leistungsfall                                   AS claim_hk,
    DATE_DIFF('day', c.ereignis, c.eingang)              AS reporting_delay_days,
    DATE_DIFF('day', c.beginn, c.ereignis)               AS policy_age_days,
    c.betrag / MEDIAN(c.betrag) OVER ()                  AS amount_vs_median,
    (SELECT COUNT(*) FROM claims p
      WHERE p.hk_vertrag = c.hk_vertrag AND p.ereignis < c.ereignis
        AND p.ereignis >= c.ereignis - INTERVAL 3 YEAR)  AS prior_claims_3y,
    CASE c.vertriebsweg WHEN 'Telefon' THEN 'phone' ELSE 'agent' END AS channel,  -- Makler and Ausschließlichkeit
    c.schilderung                                        AS description,
    c.betrug_bestaetigt                                  AS is_fraud
    , c.holder_name  -- master data for pseudonymisation, never published
FROM claims c;
