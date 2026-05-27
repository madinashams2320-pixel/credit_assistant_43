"""
AI Credit Decision Assistant — trilingual Streamlit MVP
Dissertation: Developing an AI-Based Credit Decision Assistant for Responsible Borrowing
in Digital Financial Services.

Key characteristics:
- Not financial advice, not a credit score, not a bank decision.
- Forecasts repayment burden across the FULL loan term (up to 20 years).
- Macro dataset is loaded automatically — never exposed to the user.
- Supports English / Russian / Uzbek Latin.
- Uses Plotly for interactive charts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ══════════════════════════════════════════════════════════════
# PAGE CONFIG  (must be first Streamlit call)
# ══════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="AI Credit Decision Assistant",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ══════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════

APP_DIR   = Path(__file__).resolve().parent
DATA_FILE = APP_DIR / "data_fw.xlsx"
MAIN_SHEET = "Final_Monthly_ML_Dataset"

PRESSURE_TO_NUM = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
NUM_TO_PRESSURE = {0: "Low", 1: "Medium", 2: "High", 3: "Critical"}

FEATURE_COLUMNS = [
    "policy_rate_pct", "inflation_yoy_pct", "cpi_mom_pct",
    "nominal_wage_monthly_approx", "real_wage_growth_pct",
    "real_policy_rate_pct", "debt_burden_indicator_pct",
]
REQUIRED_COLUMNS = [
    "date", "policy_rate_pct", "inflation_yoy_pct", "cpi_mom_pct",
    "nominal_wage_monthly_approx", "real_wage_growth_pct",
    "real_policy_rate_pct", "debt_burden_indicator_pct", "repayment_pressure_level",
]

LANG_OPTIONS = {"English": "en", "Русский": "ru", "O'zbekcha": "uz"}

# ══════════════════════════════════════════════════════════════
# TRANSLATIONS
# ══════════════════════════════════════════════════════════════

TR: dict[str, dict[str, str]] = {
"en": {
    "hero_title": "AI Credit Decision Assistant",
    "hero_subtitle": "Understand whether a loan may become financially burdensome over 5, 10 or more years. Economic context is included automatically.",
    "lang_label": "Language",
    "intro_title": "What this tool does",
    "intro_text": "You enter your loan and budget details. The assistant automatically considers expected price growth, average salary trends and credit market conditions in Uzbekistan. The result is a long-term repayment burden outlook — not a bank decision.",
    "context_auto": "The calculation automatically includes economic context: expected price growth, average salary dynamics and refinancing rate trends.",

    "sec_loan": "1 · Loan details",
    "loan_amount": "Loan amount (UZS)",
    "annual_interest": "Annual interest rate (%)",
    "loan_term": "Loan term",
    "loan_start": "Expected loan start month",
    "term_months_label": "= months",

    "sec_financial": "2 · Your monthly budget",
    "monthly_income": "Monthly net income (UZS)",
    "essential_expenses": "Essential monthly expenses (UZS)",
    "existing_payments": "Existing loan payments per month (UZS)",
    "current_balance": "Current savings / balance (UZS)",
    "salary_day": "Salary day of month",
    "payment_day": "Payment due day of month",

    "sec_assumptions": "3 · Income & expense assumptions",
    "salary_projection": "How should your salary be projected?",
    "salary_follow_avg": "Follow expected salary dynamics",
    "salary_fixed": "Use my own salary growth estimate",
    "salary_none": "Assume no salary growth",
    "salary_growth": "Your expected annual salary growth (%)",
    "expenses_inflation": "Let expenses grow with expected price growth",

    "sec_context": "4 · Your situation",
    "q_salary_stable": "Is your salary stable or may it be delayed?",
    "q_salary_stable_yes": "Stable",
    "q_salary_stable_no": "May be delayed",
    "q_credit_purpose": "What is the credit for?",
    "q_credit_purpose_opts": ["Essential need (health, housing, education)", "Business / investment", "Consumer goods / electronics", "Travel / entertainment", "Refinancing an existing loan", "Other"],
    "q_penalties": "Do you fully understand all fees and early-repayment penalties?",
    "q_penalties_yes": "Yes, fully",
    "q_penalties_no": "Not fully",
    "q_delay_pay": "Could you still make the payment if your salary is delayed by 3 days?",
    "q_delay_pay_yes": "Yes",
    "q_delay_pay_no": "Not sure",
    "q_new_for_old": "Is this new loan intended to repay another existing loan?",
    "q_new_for_old_yes": "Yes",
    "q_new_for_old_no": "No",

    "run_button": "Analyse long-term repayment burden",

    "result_title": "Long-term repayment outlook",
    "key_numbers": "Key indicators",
    "monthly_payment": "Monthly payment",
    "avg_pti": "Avg payment-to-income",
    "max_debt": "Max total debt burden",
    "min_cash": "Lowest monthly cash after payment",
    "first_high_month": "First high-burden month",
    "burden_distribution": "Burden distribution over the loan term",
    "low_months": "Low-burden months",
    "medium_months": "Medium-burden months",
    "high_months": "High-burden months",
    "critical_months": "Critical-burden months",

    "chart_burden_title": "Monthly repayment burden level over the loan term",
    "chart_cash_title": "Projected monthly free cash after payments (UZS)",
    "chart_macro_title": "Expected economic context over the loan term",
    "forecast_caption": "The chart shows how repayment pressure may change month by month during the loan term.",

    "why_result": "Why this result?",
    "improve_result": "Personalised recommendations",

    "monthly_table": "Monthly simulation table",
    "download_csv": "Download monthly simulation (CSV)",

    "low_burden": "Low",
    "medium_burden": "Medium",
    "high_burden": "High",
    "critical_burden": "Critical",

    "result_low_title": "✅ The loan appears manageable",
    "result_low_body": "Under the forecasted conditions, the loan is unlikely to create high pressure for most months. Stay aware of inflation, income stability and payment timing.",
    "result_medium_title": "⚠️ The loan may create moderate pressure",
    "result_medium_body": "The loan may be manageable, but some months can create repayment pressure. Consider lowering the monthly payment, moving the payment date after salary, or keeping a larger safety buffer.",
    "result_high_title": "🔶 The loan may become highly burdensome",
    "result_high_body": "The forecast suggests this loan may create high repayment pressure during the loan term. Consider reducing the amount, adjusting the terms, or postponing until income is more stable.",
    "result_critical_title": "🔴 Critical burden — the loan may be financially risky",
    "result_critical_body": "The forecast indicates critical repayment pressure for a significant portion of the loan term. Do not proceed without reviewing alternatives. Consider a much smaller amount, a longer preparation period, or delaying the loan entirely.",

    "reason_payment_40": "Monthly payment is 40% or more of projected income",
    "reason_payment_25": "Monthly payment is 25–40% of projected income",
    "reason_debt_50": "Total debt burden is 50% or more of projected income",
    "reason_debt_35": "Total debt burden is 35–50% of projected income",
    "reason_cash_negative": "Monthly cash after expenses and loan payment is negative",
    "reason_cash_low": "Cash buffer after payment is below 10% of projected income",
    "reason_balance_negative": "Projected savings balance may become negative during the loan term",
    "reason_income_below_avg": "Projected income is below 80% of expected average salary",
    "reason_payment_before_salary": "Payment date comes before salary date — timing risk",
    "reason_macro_high": "Expected economic conditions indicate high repayment pressure",
    "reason_macro_medium": "Expected economic conditions indicate medium repayment pressure",
    "reason_inflation_high": "Expected price growth (inflation) is high",

    "rec_payment_date": "Move the payment date to after the salary date to reduce timing risk.",
    "rec_reduce_amount": "Reduce the loan amount or choose a longer term to lower the monthly payment.",
    "rec_avoid_debt": "Avoid taking additional loans while this credit is active.",
    "rec_buffer": "Increase your savings buffer before taking the loan, or postpone the loan.",
    "rec_expenses": "Your essential expenses take a large share of income. Review whether any fixed cost can be reduced.",
    "rec_monitor": "Monitor income stability, price growth and payment timing throughout the loan term.",
    "rec_salary_unstable": "Your salary may be delayed. Keep at least 1–2 months of payment in accessible savings.",
    "rec_non_urgent": "This credit is for a non-essential purpose. Consider waiting until your financial position is stronger.",
    "rec_penalties": "You are not fully aware of all fees and penalties. Ask the lender for a full cost breakdown before signing.",
    "rec_no_delay": "You are not confident about paying if salary is delayed. Increase your cash buffer before proceeding.",
    "rec_debt_cycle": "Taking a new loan to repay an old one carries a risk of a debt cycle. Explore restructuring or renegotiation first.",
    "rec_income_below_avg": "Your income is below the expected average salary. The repayment will require a high share of income.",
    "rec_critical_warning": "The overall burden is critical. Do not proceed without exploring alternatives: a smaller loan amount, a longer term, or delaying the loan.",

    "economic_context_label": "Expected economic context included automatically",
    "economic_context_note": "This section is shown for transparency only. You do not need to understand macroeconomic variables to use the assistant — they are used internally.",

    "col_date": "Date", "col_month": "Loan month", "col_payment": "Monthly payment",
    "col_income": "Proj. income", "col_expenses": "Proj. expenses",
    "col_pti": "PTI %", "col_debt": "Total debt %", "col_cash": "Free cash",
    "col_balance": "Balance", "col_inflation": "Inflation %", "col_rate": "Rate %",
    "col_avg_salary": "Avg salary", "col_burden": "Burden level",

    "dataset_missing": "The economic dataset (data_fw.xlsx) was not found. Please place it in the same folder as app.py on GitHub.",
    "income_error": "Monthly income must be greater than zero.",
    "forecast_error": "The forecast could not be generated for the full loan term. Please check the dataset.",
    "loaded_ok": "Economic dataset loaded",
    "disclaimer_short": "Research MVP · Not financial advice · Not a credit score · Not a bank decision.",
    "research_disclaimer": "Research MVP created for dissertation demonstration purposes only. It is not financial advice, not a credit score, not a bank decision, and does not approve or reject credit applications. The forecast is model-based and should not be interpreted as an official economic forecast.",
    "n_a": "N/A",
},

"ru": {
    "hero_title": "AI Credit Decision Assistant",
    "hero_subtitle": "Проверьте, может ли кредит стать финансовой нагрузкой через 5, 10 или больше лет. Экономический контекст учитывается автоматически.",
    "lang_label": "Язык",
    "intro_title": "Что делает этот инструмент",
    "intro_text": "Вы вводите данные о кредите и бюджете. Ассистент автоматически учитывает ожидаемый рост цен, динамику средней зарплаты и условия кредитного рынка в Узбекистане. Результат — прогноз долгосрочной нагрузки, а не решение банка.",
    "context_auto": "Расчёт автоматически включает экономический контекст: ожидаемый рост цен, динамику средней зарплаты и тренды ставки рефинансирования.",

    "sec_loan": "1 · Данные кредита",
    "loan_amount": "Сумма кредита (сум)",
    "annual_interest": "Годовая процентная ставка (%)",
    "loan_term": "Срок кредита",
    "loan_start": "Ожидаемый месяц начала кредита",
    "term_months_label": "= месяцев",

    "sec_financial": "2 · Ваш ежемесячный бюджет",
    "monthly_income": "Ежемесячный чистый доход (сум)",
    "essential_expenses": "Обязательные ежемесячные расходы (сум)",
    "existing_payments": "Текущие выплаты по кредитам в месяц (сум)",
    "current_balance": "Текущие сбережения / баланс (сум)",
    "salary_day": "День получения зарплаты",
    "payment_day": "День платежа по кредиту",

    "sec_assumptions": "3 · Предположения о доходах и расходах",
    "salary_projection": "Как прогнозировать вашу зарплату?",
    "salary_follow_avg": "Следовать ожидаемой динамике зарплат",
    "salary_fixed": "Использовать моё предположение о росте зарплаты",
    "salary_none": "Считать, что зарплата не растёт",
    "salary_growth": "Ожидаемый годовой рост зарплаты (%)",
    "expenses_inflation": "Учитывать рост расходов из-за роста цен",

    "sec_context": "4 · Ваша ситуация",
    "q_salary_stable": "Ваша зарплата стабильна или может задержаться?",
    "q_salary_stable_yes": "Стабильная",
    "q_salary_stable_no": "Может задержаться",
    "q_credit_purpose": "Для чего нужен кредит?",
    "q_credit_purpose_opts": ["Острая необходимость (здоровье, жильё, учёба)", "Бизнес / инвестиции", "Потребительские товары / электроника", "Путешествие / развлечения", "Погашение другого кредита", "Другое"],
    "q_penalties": "Вы полностью понимаете все комиссии и условия досрочного погашения?",
    "q_penalties_yes": "Да, полностью",
    "q_penalties_no": "Не полностью",
    "q_delay_pay": "Сможете ли вы сделать платёж, если зарплата задержится на 3 дня?",
    "q_delay_pay_yes": "Да",
    "q_delay_pay_no": "Не уверен(а)",
    "q_new_for_old": "Вы берёте новый кредит, чтобы погасить другой?",
    "q_new_for_old_yes": "Да",
    "q_new_for_old_no": "Нет",

    "run_button": "Проанализировать долгосрочную нагрузку",

    "result_title": "Прогноз долгосрочной нагрузки",
    "key_numbers": "Ключевые показатели",
    "monthly_payment": "Ежемесячный платёж",
    "avg_pti": "Средн. доля платежа от дохода",
    "max_debt": "Макс. общая долговая нагрузка",
    "min_cash": "Мин. остаток после платежа",
    "first_high_month": "Первый месяц высокой нагрузки",
    "burden_distribution": "Распределение нагрузки за срок кредита",
    "low_months": "Месяцев с низкой нагрузкой",
    "medium_months": "Месяцев со средней нагрузкой",
    "high_months": "Месяцев с высокой нагрузкой",
    "critical_months": "Месяцев с критической нагрузкой",

    "chart_burden_title": "Уровень нагрузки по месяцам за срок кредита",
    "chart_cash_title": "Прогнозный свободный остаток после платежей (сум)",
    "chart_macro_title": "Ожидаемый экономический контекст за срок кредита",
    "forecast_caption": "График показывает, как платёжная нагрузка может меняться по месяцам в течение срока кредита.",

    "why_result": "Почему такой результат?",
    "improve_result": "Персональные рекомендации",

    "monthly_table": "Помесячная таблица симуляции",
    "download_csv": "Скачать CSV с симуляцией",

    "low_burden": "Низкая",
    "medium_burden": "Средняя",
    "high_burden": "Высокая",
    "critical_burden": "Критическая",

    "result_low_title": "✅ Кредит выглядит управляемым",
    "result_low_body": "При прогнозируемых условиях кредит вряд ли создаст высокую нагрузку в большинстве месяцев. Следите за инфляцией, стабильностью дохода и датой платежа.",
    "result_medium_title": "⚠️ Кредит может создавать умеренную нагрузку",
    "result_medium_body": "Кредит может быть управляемым, но в отдельные месяцы нагрузка может вырасти. Стоит снизить ежемесячный платёж, перенести дату платежа после зарплаты или увеличить финансовый буфер.",
    "result_high_title": "🔶 Кредит может стать высокой нагрузкой",
    "result_high_body": "Прогноз показывает высокую нагрузку в части срока кредита. Рассмотрите уменьшение суммы, изменение условий или перенос кредита до более стабильного дохода.",
    "result_critical_title": "🔴 Критическая нагрузка — кредит может быть финансово рискованным",
    "result_critical_body": "Прогноз указывает на критическую нагрузку в значительной части срока. Не принимайте решение без анализа альтернатив: меньшая сумма, более долгий период подготовки или полный перенос кредита.",

    "reason_payment_40": "Ежемесячный платёж составляет 40% и более от прогнозного дохода",
    "reason_payment_25": "Ежемесячный платёж составляет 25–40% от прогнозного дохода",
    "reason_debt_50": "Общая долговая нагрузка составляет 50% и более от прогнозного дохода",
    "reason_debt_35": "Общая долговая нагрузка составляет 35–50% от прогнозного дохода",
    "reason_cash_negative": "Денежный поток после расходов и платежа отрицательный",
    "reason_cash_low": "Остаток после платежа ниже 10% прогнозного дохода",
    "reason_balance_negative": "Прогнозный баланс сбережений может стать отрицательным",
    "reason_income_below_avg": "Прогнозный доход ниже 80% ожидаемой средней зарплаты",
    "reason_payment_before_salary": "Дата платежа раньше даты зарплаты — риск по срокам",
    "reason_macro_high": "Ожидаемые экономические условия указывают на высокое давление",
    "reason_macro_medium": "Ожидаемые экономические условия указывают на среднее давление",
    "reason_inflation_high": "Ожидаемый рост цен (инфляция) высокий",

    "rec_payment_date": "Перенесите дату платежа после зарплаты, чтобы снизить риск по срокам.",
    "rec_reduce_amount": "Уменьшите сумму кредита или выберите более длительный срок для снижения ежемесячного платежа.",
    "rec_avoid_debt": "Не берите дополнительные кредиты, пока этот активен.",
    "rec_buffer": "Увеличьте финансовый буфер перед взятием кредита или отложите его.",
    "rec_expenses": "Обязательные расходы занимают большую долю дохода. Проверьте, можно ли сократить фиксированные расходы.",
    "rec_monitor": "Следите за стабильностью дохода, ростом цен и датой платежа в течение срока кредита.",
    "rec_salary_unstable": "Ваша зарплата может задержаться. Держите не менее 1–2 месячных платежей на доступном счёте.",
    "rec_non_urgent": "Кредит на неострую нужду. Рассмотрите возможность подождать до более сильной финансовой позиции.",
    "rec_penalties": "Вы не полностью знаете все комиссии и штрафы. Попросите кредитора предоставить полный расчёт стоимости.",
    "rec_no_delay": "Вы не уверены, сможете ли заплатить при задержке зарплаты. Увеличьте финансовый буфер перед оформлением.",
    "rec_debt_cycle": "Новый кредит для погашения старого несёт риск долговой ловушки. Сначала изучите возможность реструктуризации.",
    "rec_income_below_avg": "Ваш доход ниже ожидаемой средней зарплаты. Платёж будет занимать высокую долю дохода.",
    "rec_critical_warning": "Общая нагрузка критическая. Не принимайте решение без анализа альтернатив: меньший кредит, другие сроки или перенос.",

    "economic_context_label": "Ожидаемый экономический контекст, учтённый автоматически",
    "economic_context_note": "Этот блок показан только для прозрачности. Пользователю не нужно разбираться в макроэкономических показателях — система использует их в фоновом режиме.",

    "col_date": "Дата", "col_month": "Месяц", "col_payment": "Платёж",
    "col_income": "Доход", "col_expenses": "Расходы",
    "col_pti": "П/Д %", "col_debt": "Долг %", "col_cash": "Остаток",
    "col_balance": "Баланс", "col_inflation": "Инфл. %", "col_rate": "Ставка %",
    "col_avg_salary": "Ср. зарплата", "col_burden": "Нагрузка",

    "dataset_missing": "Экономический датасет (data_fw.xlsx) не найден. Поместите его в ту же папку GitHub, где находится app.py.",
    "income_error": "Ежемесячный доход должен быть больше нуля.",
    "forecast_error": "Не удалось построить прогноз на весь срок кредита. Проверьте датасет.",
    "loaded_ok": "Экономический датасет загружен",
    "disclaimer_short": "Research MVP · Не финансовый совет · Не кредитный скоринг · Не решение банка.",
    "research_disclaimer": "Research MVP создан только для демонстрации в диссертации. Это не финансовый совет, не кредитный скоринг и не банковское решение. Не одобряет и не отклоняет заявки на кредит. Прогноз является модельной оценкой.",
    "n_a": "Н/Д",
},

"uz": {
    "hero_title": "AI Credit Decision Assistant",
    "hero_subtitle": "Kredit 5, 10 yoki undan ko'proq yil davomida moliyaviy yuk bo'lishi mumkinmi — tekshiring. Iqtisodiy kontekst avtomatik hisobga olinadi.",
    "lang_label": "Til",
    "intro_title": "Bu vosita nima qiladi",
    "intro_text": "Siz kredit va byudjet ma'lumotlarini kiritasiz. Assistent O'zbekistondagi kutilayotgan narx o'sishi, o'rtacha ish haqi tendensiyalari va kredit bozori sharoitlarini avtomatik hisobga oladi. Natija — uzoq muddatli to'lov yuklamasi prognozi, bank qarori emas.",
    "context_auto": "Hisob-kitob avtomatik iqtisodiy kontekstni o'z ichiga oladi: kutilayotgan narx o'sishi, o'rtacha ish haqi dinamikasi va qayta moliyalash stavkasi trendlari.",

    "sec_loan": "1 · Kredit ma'lumotlari",
    "loan_amount": "Kredit miqdori (so'm)",
    "annual_interest": "Yillik foiz stavkasi (%)",
    "loan_term": "Kredit muddati",
    "loan_start": "Kredit boshlanish oyi",
    "term_months_label": "= oy",

    "sec_financial": "2 · Oylik byudjetingiz",
    "monthly_income": "Oylik sof daromad (so'm)",
    "essential_expenses": "Majburiy oylik xarajatlar (so'm)",
    "existing_payments": "Mavjud kredit to'lovlari / oy (so'm)",
    "current_balance": "Joriy jamg'arma / balans (so'm)",
    "salary_day": "Ish haqi keladigan kun",
    "payment_day": "Kredit to'lovi kuni",

    "sec_assumptions": "3 · Daromad va xarajat taxminlari",
    "salary_projection": "Ish haqingiz qanday prognoz qilinsin?",
    "salary_follow_avg": "Kutilayotgan ish haqi dinamikasiga ergashsin",
    "salary_fixed": "Mening shaxsiy taxminimdan foydalanish",
    "salary_none": "Ish haqi o'smaydi deb hisoblash",
    "salary_growth": "Kutilayotgan yillik ish haqi o'sishi (%)",
    "expenses_inflation": "Xarajatlar kutilayotgan narx o'sishi bilan o'ssin",

    "sec_context": "4 · Sizning vaziyatingiz",
    "q_salary_stable": "Ish haqingiz barqarormi yoki kechikishi mumkinmi?",
    "q_salary_stable_yes": "Barqaror",
    "q_salary_stable_no": "Kechikishi mumkin",
    "q_credit_purpose": "Kredit nima uchun kerak?",
    "q_credit_purpose_opts": ["Shoshilinch ehtiyoj (sog'liq, uy-joy, ta'lim)", "Biznes / investitsiya", "Iste'mol tovarlari / elektronika", "Sayohat / ko'ngil ochar", "Boshqa kreditni to'lash uchun", "Boshqa"],
    "q_penalties": "Barcha to'lovlar va muddatidan oldin to'lash shartlarini to'liq bilasizmi?",
    "q_penalties_yes": "Ha, to'liq",
    "q_penalties_no": "To'liq emas",
    "q_delay_pay": "Ish haqi 3 kun kechiksa ham to'lovni amalga oshira olasizmi?",
    "q_delay_pay_yes": "Ha",
    "q_delay_pay_no": "Ishonchim yo'q",
    "q_new_for_old": "Bu yangi kredit boshqa kreditni to'lash uchunmi?",
    "q_new_for_old_yes": "Ha",
    "q_new_for_old_no": "Yo'q",

    "run_button": "Uzoq muddatli to'lov yuklamasini tahlil qilish",

    "result_title": "Uzoq muddatli to'lov prognozi",
    "key_numbers": "Asosiy ko'rsatkichlar",
    "monthly_payment": "Oylik to'lov",
    "avg_pti": "O'rtacha to'lov/daromad",
    "max_debt": "Maks. umumiy qarz yuklamasi",
    "min_cash": "Eng past oylik qoldiq",
    "first_high_month": "Birinchi yuqori yuklamali oy",
    "burden_distribution": "Kredit muddati bo'yicha yuklama taqsimoti",
    "low_months": "Past yuklamali oylar",
    "medium_months": "O'rtacha yuklamali oylar",
    "high_months": "Yuqori yuklamali oylar",
    "critical_months": "Kritik yuklamali oylar",

    "chart_burden_title": "Kredit muddati davomida oylik yuklama darajasi",
    "chart_cash_title": "To'lovlardan keyingi prognoz erkin qoldiq (so'm)",
    "chart_macro_title": "Kredit muddati davomida kutilayotgan iqtisodiy kontekst",
    "forecast_caption": "Grafik tanlangan kredit muddati davomida to'lov bosimi oyma-oy qanday o'zgarishi mumkinligini ko'rsatadi.",

    "why_result": "Nega bunday natija?",
    "improve_result": "Shaxsiy tavsiyalar",

    "monthly_table": "Oyma-oy simulyatsiya jadvali",
    "download_csv": "Simulyatsiya CSV yuklab olish",

    "low_burden": "Past",
    "medium_burden": "O'rtacha",
    "high_burden": "Yuqori",
    "critical_burden": "Kritik",

    "result_low_title": "✅ Kredit boshqariladigan ko'rinadi",
    "result_low_body": "Prognoz qilingan sharoitlarda kredit aksariyat oylarda yuqori bosim yaratmasligi mumkin. Inflyatsiya, daromad barqarorligi va to'lov sanasini kuzatib boring.",
    "result_medium_title": "⚠️ Kredit o'rtacha bosim yaratishi mumkin",
    "result_medium_body": "Kredit boshqarilishi mumkin, ammo ayrim oylarda bosim oshishi mumkin. Oylik to'lovni kamaytirish, to'lov sanasini ish haqidan keyinga ko'chirish yoki katta bufer saqlashni ko'rib chiqing.",
    "result_high_title": "🔶 Kredit yuqori yuklamaga aylanishi mumkin",
    "result_high_body": "Prognoz kredit muddatining bir qismida yuqori bosimni ko'rsatadi. Miqdorni kamaytirish, shartlarni o'zgartirish yoki daromad barqarorlashguncha kechiktirishni ko'rib chiqing.",
    "result_critical_title": "🔴 Kritik yuklama — kredit moliyaviy xavfli bo'lishi mumkin",
    "result_critical_body": "Prognoz muddatning muhim qismida kritik to'lov bosimini ko'rsatadi. Alternativalarni ko'rib chiqmasdan qaror qabul qilmang: kichikroq miqdor, uzoqroq tayyorgarlik muddati yoki kreditni butunlay kechiktirish.",

    "reason_payment_40": "Oylik to'lov prognoz daromadining 40% yoki undan ko'prog'ini tashkil qiladi",
    "reason_payment_25": "Oylik to'lov prognoz daromadining 25–40% qismini tashkil qiladi",
    "reason_debt_50": "Umumiy qarz yuklamasi prognoz daromadining 50% yoki undan ko'prog'ini tashkil qiladi",
    "reason_debt_35": "Umumiy qarz yuklamasi prognoz daromadining 35–50% qismini tashkil qiladi",
    "reason_cash_negative": "Xarajatlar va kredit to'lovidan keyingi oylik pul oqimi manfiy",
    "reason_cash_low": "To'lovdan keyingi qoldiq prognoz daromadining 10% dan past",
    "reason_balance_negative": "Prognoz jamg'arma balansi kredit muddati davomida manfiy bo'lishi mumkin",
    "reason_income_below_avg": "Prognoz daromad kutilayotgan o'rtacha ish haqining 80% dan past",
    "reason_payment_before_salary": "To'lov sanasi ish haqi sanasidan oldin — muddat xavfi",
    "reason_macro_high": "Kutilayotgan iqtisodiy sharoitlar yuqori to'lov bosimini ko'rsatadi",
    "reason_macro_medium": "Kutilayotgan iqtisodiy sharoitlar o'rtacha to'lov bosimini ko'rsatadi",
    "reason_inflation_high": "Kutilayotgan narx o'sishi (inflyatsiya) yuqori",

    "rec_payment_date": "To'lov sanasini ish haqi sanasidan keyinga ko'chiring — bu muddat xavfini kamaytiradi.",
    "rec_reduce_amount": "Kredit miqdorini kamaytiring yoki oylik to'lovni pasaytiradigan uzoqroq muddatni tanlang.",
    "rec_avoid_debt": "Ushbu kredit faol bo'lganda qo'shimcha kredit olmang.",
    "rec_buffer": "Kredit olishdan oldin moliyaviy buferni oshiring yoki kreditni kechiktiring.",
    "rec_expenses": "Majburiy xarajatlar daromadning katta qismini egallaydi. Doimiy xarajatlarni kamaytirish imkonini tekshiring.",
    "rec_monitor": "Kredit muddati davomida daromad barqarorligi, narx o'sishi va to'lov sanasini kuzatib boring.",
    "rec_salary_unstable": "Ish haqingiz kechikishi mumkin. Kamida 1–2 oylik to'lovni oson kirib bo'ladigan hisobda saqlang.",
    "rec_non_urgent": "Kredit shoshilinch bo'lmagan maqsad uchun. Moliyaviy holat yaxshilangunga qadar kutishni ko'rib chiqing.",
    "rec_penalties": "Barcha to'lovlar va jarimalarni bilmaysiz. Imzolashdan oldin kreditordan to'liq xarajat hisob-kitobini so'rang.",
    "rec_no_delay": "Ish haqi kechiksa to'lay olmasligingizdan xavotirdasiz. Rasmiylashtirmasdan oldin moliyaviy buferni oshiring.",
    "rec_debt_cycle": "Eski kreditni to'lash uchun yangi kredit olish qarz tuzoqchasi xavfini oshiradi. Avval qayta tuzish imkonini o'rganing.",
    "rec_income_below_avg": "Daromadingiz kutilayotgan o'rtacha ish haqidan past. To'lov daromadning katta qismini egallaydi.",
    "rec_critical_warning": "Umumiy yuklama kritik. Alternativalarni ko'rib chiqmasdan qaror qabul qilmang: kichikroq kredit, boshqa shartlar yoki kechiktirish.",

    "economic_context_label": "Avtomatik hisobga olingan kutilayotgan iqtisodiy kontekst",
    "economic_context_note": "Bu bo'lim faqat shaffoflik uchun ko'rsatiladi. Foydalanuvchi makroiqtisodiy ko'rsatkichlarni tushunishi shart emas — tizim ularni avtomatik ishlatadi.",

    "col_date": "Sana", "col_month": "Oy", "col_payment": "To'lov",
    "col_income": "Daromad", "col_expenses": "Xarajatlar",
    "col_pti": "T/D %", "col_debt": "Qarz %", "col_cash": "Qoldiq",
    "col_balance": "Balans", "col_inflation": "Inflyatsiya %", "col_rate": "Stavka %",
    "col_avg_salary": "O'rt. ish haqi", "col_burden": "Yuklama",

    "dataset_missing": "Iqtisodiy dataset (data_fw.xlsx) topilmadi. Uni app.py bilan bir xil GitHub papkasiga joylashtiring.",
    "income_error": "Oylik daromad noldan katta bo'lishi kerak.",
    "forecast_error": "Kredit muddatining to'liq prognozi tuzilmadi. Datasetni tekshiring.",
    "loaded_ok": "Iqtisodiy dataset yuklandi",
    "disclaimer_short": "Research MVP · Moliyaviy maslahat emas · Kredit skoringi emas · Bank qarori emas.",
    "research_disclaimer": "Bu MVP faqat dissertatsiya namoyishi uchun yaratilgan. Bu moliyaviy maslahat, kredit skoringi yoki bank qarori emas va kreditni tasdiqlamaydi/rad etmaydi. Prognoz modelga asoslangan.",
    "n_a": "Ma'lum emas",
},
}  # end TR

# ══════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════

st.markdown("""
<style>
.main > .block-container {max-width: 1060px; padding-top: 1rem; padding-bottom: 3rem;}
.hero {
    background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 55%, #60a5fa 100%);
    border-radius: 24px; padding: 28px 34px; color: white; margin-bottom: 18px;
}
.hero h1 {font-size: 1.85rem; font-weight: 850; margin: 0 0 7px; letter-spacing: -0.04em;}
.hero p  {margin: 0; opacity: 0.93; font-size: 0.98rem;}
.info-box  {background:#eff6ff; border:1px solid #bfdbfe; border-radius:16px; padding:14px 18px; color:#1e3a8a; margin-bottom:12px;}
.green-box {background:#ecfdf5; border:1.5px solid #6ee7b7; border-radius:18px; padding:18px 22px; color:#065f46; margin-bottom:12px;}
.warn-box  {background:#fffbeb; border:1.5px solid #fcd34d; border-radius:18px; padding:18px 22px; color:#92400e; margin-bottom:12px;}
.high-box  {background:#fff7ed; border:1.5px solid #fdba74; border-radius:18px; padding:18px 22px; color:#c2410c; margin-bottom:12px;}
.crit-box  {background:#fef2f2; border:1.5px solid #fca5a5; border-radius:18px; padding:18px 22px; color:#991b1b; margin-bottom:12px;}
.soft-card {background:#fff; border:1px solid #e2e8f0; border-radius:18px; padding:18px 22px; box-shadow:0 4px 16px rgba(15,23,42,.05);}
.metric-label {color:#64748b; font-size:0.84rem; font-weight:650; margin-bottom:3px;}
.metric-value {color:#0f172a; font-size:1.3rem; font-weight:850; letter-spacing:-0.03em;}
.low-pill    {display:inline-block;padding:5px 14px;border-radius:999px;font-weight:800;background:#ecfdf5;color:#047857;border:1px solid #6ee7b7;}
.medium-pill {display:inline-block;padding:5px 14px;border-radius:999px;font-weight:800;background:#fffbeb;color:#b45309;border:1px solid #fcd34d;}
.high-pill   {display:inline-block;padding:5px 14px;border-radius:999px;font-weight:800;background:#fff7ed;color:#c2410c;border:1px solid #fdba74;}
.crit-pill   {display:inline-block;padding:5px 14px;border-radius:999px;font-weight:800;background:#fef2f2;color:#991b1b;border:1px solid #fca5a5;}
.disclaimer  {background:#f8fafc;border:1px dashed #cbd5e1;border-radius:12px;padding:13px 16px;font-size:0.83rem;color:#475569;margin-top:1.5rem;}
.small-muted {color:#64748b; font-size:0.84rem;}
.sec-header  {font-size:1.05rem;font-weight:800;color:#1e3a8a;margin-top:1.4rem;margin-bottom:0.7rem;letter-spacing:-0.02em;}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# LANGUAGE SELECTOR — top of page
# ══════════════════════════════════════════════════════════════

lang_col, _ = st.columns([2, 8])
with lang_col:
    selected_lang_label = st.selectbox(
        "🌐 Language / Язык / Til",
        list(LANG_OPTIONS.keys()),
        index=0,
        label_visibility="collapsed",
    )
LANG: str = LANG_OPTIONS[selected_lang_label]


def t(key: str) -> str:
    return TR.get(LANG, TR["en"]).get(key, TR["en"].get(key, key))


def pressure_display(level: str) -> str:
    return {
        "Low": t("low_burden"), "Medium": t("medium_burden"),
        "High": t("high_burden"), "Critical": t("critical_burden"),
    }.get(level, level)


def pressure_badge(level: str) -> str:
    css = {"Low": "low-pill", "Medium": "medium-pill", "High": "high-pill", "Critical": "crit-pill"}.get(level, "medium-pill")
    return f'<span class="{css}">{pressure_display(level)}</span>'

# ══════════════════════════════════════════════════════════════
# HERO + INTRO
# ══════════════════════════════════════════════════════════════

st.markdown(f"""
<div class="hero">
  <h1>💳 {t('hero_title')}</h1>
  <p>{t('hero_subtitle')}</p>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="info-box">
<b>{t('intro_title')}</b><br>{t('intro_text')}
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════

def fmt_uzs(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:,.0f}".replace(",", " ") + " UZS"

def fmt_pct(v, d=1) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.{d}f}%"

def annuity_payment(principal: float, annual_rate_pct: float, months: int) -> float:
    if principal <= 0 or months <= 0:
        return 0.0
    r = annual_rate_pct / 100 / 12
    if r == 0:
        return principal / months
    return principal * r * (1 + r) ** months / ((1 + r) ** months - 1)

def simple_metric(label: str, value: str):
    st.markdown(f"""
<div class="soft-card">
  <div class="metric-label">{label}</div>
  <div class="metric-value">{value}</div>
</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# DATA LOADING — silent, automatic
# ══════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_macro_dataset() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(t("dataset_missing"))
    xls = pd.ExcelFile(DATA_FILE)
    sheet = MAIN_SHEET if MAIN_SHEET in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(DATA_FILE, sheet_name=sheet)
    df.columns = (df.columns.astype(str).str.strip()
                  .str.replace(" ", "_", regex=False).str.replace("-", "_", regex=False))
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    df = df.dropna(how="all").copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["repayment_pressure_level"] = df["repayment_pressure_level"].astype(str).str.strip()
    df = df[df["repayment_pressure_level"].isin(["Low", "Medium", "High"])].copy()
    df["pressure_numeric"] = df["repayment_pressure_level"].map({"Low":0,"Medium":1,"High":2})
    if "year" not in df.columns:
        df["year"] = df["date"].dt.year
    if "month" not in df.columns:
        df["month"] = df["date"].dt.month
    return df.reset_index(drop=True)

try:
    macro_df = load_macro_dataset()
except Exception as exc:
    st.error(str(exc))
    st.stop()

# ══════════════════════════════════════════════════════════════
# MACRO PRESSURE CLASSIFICATION (rule-based, from dissertation)
# ══════════════════════════════════════════════════════════════

def classify_macro_pressure(row) -> str:
    inflation       = float(row.get("inflation_yoy_pct", 0))
    real_wage_growth = float(row.get("real_wage_growth_pct", 0))
    real_policy_rate = float(row.get("real_policy_rate_pct", 0))
    if inflation > 11.95:
        return "High"
    if real_wage_growth > 10.28:
        return "Low"
    if real_policy_rate <= -0.35:
        return "High"
    if inflation <= 6.62:
        return "Low"
    return "Medium"

# ══════════════════════════════════════════════════════════════
# FORECASTING
# ══════════════════════════════════════════════════════════════

def damped_trend_forecast(series: pd.Series, horizon: int, lower=None, upper=None) -> np.ndarray:
    clean = pd.Series(series).astype(float).dropna().reset_index(drop=True)
    if clean.empty:
        return np.zeros(horizon)
    window = clean.tail(min(36, len(clean))).reset_index(drop=True)
    last = float(window.iloc[-1])
    slope = 0.0
    if len(window) >= 6:
        x = np.arange(len(window))
        try:
            slope, _ = np.polyfit(x, window.values, 1)
        except Exception:
            pass
    slope *= 0.35   # damping factor
    fc = np.array([last + slope * (i + 1) for i in range(horizon)], dtype=float)
    if lower is not None: fc = np.maximum(fc, lower)
    if upper is not None: fc = np.minimum(fc, upper)
    return fc

def forecast_average_salary(series: pd.Series, horizon: int) -> np.ndarray:
    clean = pd.Series(series).astype(float).dropna().reset_index(drop=True)
    if clean.empty:
        return np.ones(horizon)
    monthly_growth = float(np.clip(
        clean.pct_change().tail(24).replace([np.inf, -np.inf], np.nan).dropna().median(),
        0.001, 0.018,
    ))
    cur = float(clean.iloc[-1])
    out = []
    for _ in range(horizon):
        cur *= (1 + monthly_growth)
        out.append(cur)
    return np.array(out)

def build_macro_forecast(df: pd.DataFrame, start_date, horizon_months: int) -> pd.DataFrame:
    start_date = pd.to_datetime(start_date).to_period("M").to_timestamp()
    end_date   = start_date + pd.DateOffset(months=horizon_months - 1)
    last_date  = df["date"].max().to_period("M").to_timestamp()

    future_frames = []
    if end_date > last_date:
        future_start  = last_date + pd.DateOffset(months=1)
        future_dates  = pd.date_range(start=future_start, end=end_date, freq="MS")
        fh = len(future_dates)
        fut = pd.DataFrame({"date": future_dates})
        fut["policy_rate_pct"]             = damped_trend_forecast(df["policy_rate_pct"],             fh, lower=0, upper=40)
        fut["inflation_yoy_pct"]           = damped_trend_forecast(df["inflation_yoy_pct"],           fh, lower=0, upper=50)
        fut["cpi_mom_pct"]                 = damped_trend_forecast(df["cpi_mom_pct"],                 fh, lower=-5, upper=10)
        fut["nominal_wage_monthly_approx"] = forecast_average_salary(df["nominal_wage_monthly_approx"], fh)
        fut["debt_burden_indicator_pct"]   = damped_trend_forecast(df["debt_burden_indicator_pct"],   fh, lower=0, upper=100)
        future_frames.append(fut)

    historical = df[["date","policy_rate_pct","inflation_yoy_pct","cpi_mom_pct",
                      "nominal_wage_monthly_approx","debt_burden_indicator_pct"]].copy()
    combined = pd.concat([historical] + future_frames, ignore_index=True).sort_values("date")

    combined["nominal_wage_yoy_growth_pct"] = combined["nominal_wage_monthly_approx"].pct_change(12) * 100
    combined["real_wage_growth_pct"]  = combined["nominal_wage_yoy_growth_pct"] - combined["inflation_yoy_pct"]
    combined["real_policy_rate_pct"]  = combined["policy_rate_pct"] - combined["inflation_yoy_pct"]
    last_rwg = float(df["real_wage_growth_pct"].dropna().iloc[-1])
    combined["real_wage_growth_pct"]  = combined["real_wage_growth_pct"].fillna(last_rwg)
    combined["real_policy_rate_pct"]  = combined["real_policy_rate_pct"].fillna(
        combined["policy_rate_pct"] - combined["inflation_yoy_pct"])
    combined["predicted_macro_pressure"] = combined.apply(classify_macro_pressure, axis=1)
    combined["macro_pressure_numeric"]   = combined["predicted_macro_pressure"].map(PRESSURE_TO_NUM)

    loan_fc = combined[(combined["date"] >= start_date) & (combined["date"] <= end_date)].copy()
    loan_fc = loan_fc.head(horizon_months).copy()
    loan_fc["loan_month"] = np.arange(1, len(loan_fc) + 1)
    return loan_fc.reset_index(drop=True)

# ══════════════════════════════════════════════════════════════
# USER INPUT DATACLASS
# ══════════════════════════════════════════════════════════════

@dataclass
class UserInput:
    loan_amount: float
    annual_interest_rate_pct: float
    loan_term_months: int
    monthly_income: float
    essential_expenses: float
    existing_loan_payments: float
    current_balance: float
    salary_day: int
    payment_due_day: int
    loan_start_date: pd.Timestamp
    salary_growth_mode: str
    expected_annual_salary_growth_pct: float
    expenses_grow_with_inflation: bool
    # Context questions
    salary_stable: bool = True
    credit_purpose: str = "Other"
    knows_penalties: bool = True
    can_pay_if_delayed: bool = True
    new_for_old: bool = False

# ══════════════════════════════════════════════════════════════
# SIMULATION
# ══════════════════════════════════════════════════════════════

def simulate_user_loan_burden(user: UserInput, macro_forecast: pd.DataFrame):
    monthly_payment = annuity_payment(user.loan_amount, user.annual_interest_rate_pct, user.loan_term_months)

    rows = []
    proj_income   = float(user.monthly_income)
    proj_expenses = float(user.essential_expenses)
    proj_balance  = float(user.current_balance)
    prev_avg_sal  = float(macro_forecast["nominal_wage_monthly_approx"].iloc[0])
    fixed_growth  = (1 + user.expected_annual_salary_growth_pct / 100) ** (1/12) - 1

    for _, row in macro_forecast.iterrows():
        lm = int(row["loan_month"])
        if lm > 1:
            if user.salary_growth_mode == "follow_avg":
                cur_avg = float(row["nominal_wage_monthly_approx"])
                g = float(np.clip((cur_avg / prev_avg_sal) - 1 if prev_avg_sal > 0 else 0, -0.02, 0.03))
                proj_income *= (1 + g)
                prev_avg_sal = cur_avg
            elif user.salary_growth_mode == "fixed":
                proj_income *= (1 + fixed_growth)
            if user.expenses_grow_with_inflation:
                mom = float(np.clip(float(row["cpi_mom_pct"]) / 100, -0.03, 0.05))
                proj_expenses *= (1 + mom)

        pti   = monthly_payment / proj_income if proj_income > 0 else np.nan
        tdb   = (monthly_payment + user.existing_loan_payments) / proj_income if proj_income > 0 else np.nan
        cash  = proj_income - proj_expenses - user.existing_loan_payments - monthly_payment
        proj_balance += cash
        inc_vs_avg = proj_income / float(row["nominal_wage_monthly_approx"]) if float(row["nominal_wage_monthly_approx"]) > 0 else 1
        pay_before_sal = user.payment_due_day < user.salary_day
        macro_p = row["predicted_macro_pressure"]

        score = 0
        reason_keys: list[str] = []

        if pti >= 0.40:
            score += 3; reason_keys.append("reason_payment_40")
        elif pti >= 0.25:
            score += 1; reason_keys.append("reason_payment_25")
        if tdb >= 0.50:
            score += 3; reason_keys.append("reason_debt_50")
        elif tdb >= 0.35:
            score += 1; reason_keys.append("reason_debt_35")
        if cash < 0:
            score += 3; reason_keys.append("reason_cash_negative")
        elif proj_income > 0 and cash < proj_income * 0.10:
            score += 1; reason_keys.append("reason_cash_low")
        if proj_balance < 0:
            score += 1; reason_keys.append("reason_balance_negative")
        if inc_vs_avg < 0.80:
            score += 1; reason_keys.append("reason_income_below_avg")
        if pay_before_sal:
            score += 1; reason_keys.append("reason_payment_before_salary")
        if macro_p == "High":
            score += 2; reason_keys.append("reason_macro_high")
        elif macro_p == "Medium":
            score += 1; reason_keys.append("reason_macro_medium")
        if float(row["inflation_yoy_pct"]) >= 12:
            score += 1; reason_keys.append("reason_inflation_high")

        if score <= 1:
            burden = "Low"
        elif score <= 3:
            burden = "Medium"
        elif score <= 6:
            burden = "High"
        else:
            burden = "Critical"

        rows.append({
            "date": row["date"], "loan_month": lm,
            "monthly_payment": monthly_payment,
            "projected_user_income": proj_income,
            "projected_essential_expenses": proj_expenses,
            "payment_to_income_pct": pti * 100 if not np.isnan(pti) else np.nan,
            "total_debt_burden_pct": tdb * 100 if not np.isnan(tdb) else np.nan,
            "monthly_cash_flow_after_payment": cash,
            "projected_balance_after_payment": proj_balance,
            "expected_inflation_yoy_pct": row["inflation_yoy_pct"],
            "expected_refinancing_rate_pct": row["policy_rate_pct"],
            "expected_average_salary": row["nominal_wage_monthly_approx"],
            "expected_real_wage_growth_pct": row["real_wage_growth_pct"],
            "expected_macro_pressure": macro_p,
            "user_pressure_score": score,
            "predicted_user_repayment_burden": burden,
            "reason_keys": reason_keys,
        })

    sim = pd.DataFrame(rows)

    burden_dist = (
        sim["predicted_user_repayment_burden"]
        .value_counts()
        .reindex(["Low","Medium","High","Critical"])
        .fillna(0)
        .reset_index()
    )
    burden_dist.columns = ["burden_level","months_count"]

    n = len(sim)
    low_m  = int((sim["predicted_user_repayment_burden"]=="Low").sum())
    med_m  = int((sim["predicted_user_repayment_burden"]=="Medium").sum())
    high_m = int((sim["predicted_user_repayment_burden"]=="High").sum())
    crit_m = int((sim["predicted_user_repayment_burden"]=="Critical").sum())
    high_share = (high_m + crit_m) / n if n else 0
    crit_share = crit_m / n if n else 0
    min_cash    = float(sim["monthly_cash_flow_after_payment"].min())
    min_balance = float(sim["projected_balance_after_payment"].min())

    first_high_idx = sim[sim["predicted_user_repayment_burden"].isin(["High","Critical"])]["loan_month"].min()
    first_high = int(first_high_idx) if not pd.isna(first_high_idx) else None

    if crit_share >= 0.15 or (crit_m > 0 and min_cash < 0) or min_balance < -user.monthly_income:
        long_result = "Critical"
    elif high_share >= 0.30 or min_cash < 0 or min_balance < 0:
        long_result = "High"
    elif high_m > 0 or (med_m / n >= 0.50 if n else False):
        long_result = "Medium"
    else:
        long_result = "Low"

    summary = {
        "monthly_payment": round(monthly_payment, 2),
        "low_burden_months": low_m,
        "medium_burden_months": med_m,
        "high_burden_months": high_m,
        "critical_burden_months": crit_m,
        "average_pti_pct": round(float(sim["payment_to_income_pct"].mean()), 2),
        "max_debt_burden_pct": round(float(sim["total_debt_burden_pct"].max()), 2),
        "min_cash_flow": round(min_cash, 2),
        "first_high_month": first_high,
        "long_term_result": long_result,
    }
    return sim, burden_dist, summary

# ══════════════════════════════════════════════════════════════
# RECOMMENDATION GENERATOR
# ══════════════════════════════════════════════════════════════

def generate_recommendations(level: str, user: UserInput, summary: dict, sim: pd.DataFrame) -> list[str]:
    recs = []
    avg_pti = summary["avg_pti_pct"] if "avg_pti_pct" in summary else summary.get("average_pti_pct", 0)

    if level == "Critical":
        recs.append(t("rec_critical_warning"))
    if user.payment_due_day < user.salary_day:
        recs.append(t("rec_payment_date"))
    if avg_pti >= 25:
        recs.append(t("rec_reduce_amount"))
    if summary["max_debt_burden_pct"] >= 35:
        recs.append(t("rec_avoid_debt"))
    if summary["min_cash_flow"] < 0:
        recs.append(t("rec_buffer"))
    if user.monthly_income > 0 and user.essential_expenses / user.monthly_income > 0.45:
        recs.append(t("rec_expenses"))
    if not user.salary_stable:
        recs.append(t("rec_salary_unstable"))
    non_urgent = ["Consumer goods / electronics", "Travel / entertainment",
                  "Iste'mol tovarlari / elektronika", "Sayohat / ko'ngil ochar",
                  "Потребительские товары / электроника", "Путешествие / развлечения"]
    if any(user.credit_purpose.startswith(x[:8]) for x in non_urgent):
        recs.append(t("rec_non_urgent"))
    if not user.knows_penalties:
        recs.append(t("rec_penalties"))
    if not user.can_pay_if_delayed:
        recs.append(t("rec_no_delay"))
    if user.new_for_old:
        recs.append(t("rec_debt_cycle"))
    if summary["min_cash_flow"] >= 0 and avg_pti > 0:
        avg_sal = float(sim["expected_average_salary"].mean())
        final_inc = float(sim["projected_user_income"].iloc[-1])
        if avg_sal > 0 and final_inc / avg_sal < 0.80:
            recs.append(t("rec_income_below_avg"))
    if not recs:
        recs.append(t("rec_monitor"))
    return recs

# ══════════════════════════════════════════════════════════════
# INPUT FORM
# ══════════════════════════════════════════════════════════════

st.markdown(f'<div class="sec-header">📋 {t("sec_loan")}</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
with c1:
    loan_amount = st.number_input(t("loan_amount"), min_value=0.0, value=50_000_000.0, step=500_000.0, format="%.0f")
with c2:
    annual_interest_rate_pct = st.number_input(t("annual_interest"), min_value=0.0, max_value=100.0, value=28.0, step=0.5)
with c3:
    term_year_opts = [1, 2, 3, 5, 7, 10, 15, 20]
    year_labels = {"en": "year(s)", "ru": "лет", "uz": "yil"}
    loan_term_years = st.selectbox(
        t("loan_term"),
        term_year_opts,
        index=3,
        format_func=lambda x: f"{x} {year_labels.get(LANG,'year(s)')}",
    )
loan_term_months = int(loan_term_years * 12)

c4, c5 = st.columns([2, 1])
with c4:
    loan_start_date = st.date_input(t("loan_start"), value=date(2026, 1, 1))
with c5:
    st.metric(t("loan_term"), f"{loan_term_months} {t('term_months_label')}")

st.markdown(f'<div class="sec-header">💰 {t("sec_financial")}</div>', unsafe_allow_html=True)
c6, c7, c8 = st.columns(3)
with c6:
    monthly_income = st.number_input(t("monthly_income"), min_value=0.0, value=5_000_000.0, step=100_000.0, format="%.0f")
with c7:
    essential_expenses = st.number_input(t("essential_expenses"), min_value=0.0, value=2_000_000.0, step=100_000.0, format="%.0f")
with c8:
    existing_loan_payments = st.number_input(t("existing_payments"), min_value=0.0, value=500_000.0, step=50_000.0, format="%.0f")

c9, c10, c11 = st.columns(3)
with c9:
    current_balance = st.number_input(t("current_balance"), min_value=0.0, value=800_000.0, step=50_000.0, format="%.0f")
with c10:
    salary_day = st.slider(t("salary_day"), 1, 31, 15)
with c11:
    payment_due_day = st.slider(t("payment_day"), 1, 31, 10)

st.markdown(f'<div class="sec-header">📈 {t("sec_assumptions")}</div>', unsafe_allow_html=True)
salary_mode_labels = [t("salary_follow_avg"), t("salary_fixed"), t("salary_none")]
salary_mode_keys   = ["follow_avg", "fixed", "none"]
c12, c13, c14 = st.columns(3)
with c12:
    salary_growth_mode_label = st.selectbox(t("salary_projection"), salary_mode_labels, index=0)
    salary_growth_mode_key   = salary_mode_keys[salary_mode_labels.index(salary_growth_mode_label)]
with c13:
    expected_annual_salary_growth_pct = st.number_input(
        t("salary_growth"), min_value=-20.0, max_value=100.0, value=8.0, step=0.5,
        disabled=(salary_growth_mode_key != "fixed"),
    )
with c14:
    expenses_grow_with_inflation = st.toggle(t("expenses_inflation"), value=True)

st.markdown(f'<div class="sec-header">🙋 {t("sec_context")}</div>', unsafe_allow_html=True)
q1, q2 = st.columns(2)
with q1:
    sal_stable_ans = st.radio(
        t("q_salary_stable"),
        [t("q_salary_stable_yes"), t("q_salary_stable_no")], horizontal=True,
    )
    salary_stable = sal_stable_ans == t("q_salary_stable_yes")

    pen_ans = st.radio(
        t("q_penalties"),
        [t("q_penalties_yes"), t("q_penalties_no")], horizontal=True,
    )
    knows_penalties = pen_ans == t("q_penalties_yes")

    new_old_ans = st.radio(
        t("q_new_for_old"),
        [t("q_new_for_old_no"), t("q_new_for_old_yes")], horizontal=True,
    )
    new_for_old = new_old_ans == t("q_new_for_old_yes")

with q2:
    purpose_opts = t("q_credit_purpose_opts")
    credit_purpose = st.selectbox(t("q_credit_purpose"), purpose_opts)

    delay_ans = st.radio(
        t("q_delay_pay"),
        [t("q_delay_pay_yes"), t("q_delay_pay_no")], horizontal=True,
    )
    can_pay_if_delayed = delay_ans == t("q_delay_pay_yes")

st.markdown(f"""
<div class="info-box">ℹ️ {t('context_auto')}</div>
""", unsafe_allow_html=True)

run = st.button(t("run_button"), type="primary", use_container_width=True)

if not run:
    st.markdown(f"<div class='disclaimer'><b>{t('disclaimer_short')}</b></div>", unsafe_allow_html=True)
    st.stop()

if monthly_income <= 0:
    st.error(t("income_error"))
    st.stop()

# ══════════════════════════════════════════════════════════════
# RUN SIMULATION
# ══════════════════════════════════════════════════════════════

user = UserInput(
    loan_amount=loan_amount,
    annual_interest_rate_pct=annual_interest_rate_pct,
    loan_term_months=loan_term_months,
    monthly_income=monthly_income,
    essential_expenses=essential_expenses,
    existing_loan_payments=existing_loan_payments,
    current_balance=current_balance,
    salary_day=salary_day,
    payment_due_day=payment_due_day,
    loan_start_date=pd.to_datetime(loan_start_date).to_period("M").to_timestamp(),
    salary_growth_mode=salary_growth_mode_key,
    expected_annual_salary_growth_pct=expected_annual_salary_growth_pct,
    expenses_grow_with_inflation=expenses_grow_with_inflation,
    salary_stable=salary_stable,
    credit_purpose=credit_purpose,
    knows_penalties=knows_penalties,
    can_pay_if_delayed=can_pay_if_delayed,
    new_for_old=new_for_old,
)

macro_forecast = build_macro_forecast(macro_df, user.loan_start_date, user.loan_term_months)
if len(macro_forecast) < user.loan_term_months:
    st.error(t("forecast_error"))
    st.stop()

sim, burden_dist, summary = simulate_user_loan_burden(user, macro_forecast)
level = summary["long_term_result"]

# ══════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════

st.markdown("---")
st.markdown(f"## {t('result_title')}")

# Recommendation box
result_box_map = {"Low": ("green-box","result_low_title","result_low_body"),
                  "Medium": ("warn-box","result_medium_title","result_medium_body"),
                  "High": ("high-box","result_high_title","result_high_body"),
                  "Critical": ("crit-box","result_critical_title","result_critical_body")}
box_css, title_key, body_key = result_box_map.get(level, result_box_map["Medium"])
st.markdown(f"""
<div class="{box_css}">
<h3 style="margin-top:0;">{t(title_key)}</h3>
<p style="margin-bottom:0;">{t(body_key)}</p>
</div>
""", unsafe_allow_html=True)

# Key numbers
st.markdown(f"### {t('key_numbers')}")
mp  = summary["monthly_payment"]
avg_pti = summary["average_pti_pct"]
max_dbt = summary["max_debt_burden_pct"]
min_cf  = summary["min_cash_flow"]
fhm     = summary["first_high_month"]

m1, m2, m3, m4, m5 = st.columns(5)
with m1: simple_metric(t("monthly_payment"), fmt_uzs(mp))
with m2: simple_metric(t("avg_pti"),  fmt_pct(avg_pti))
with m3: simple_metric(t("max_debt"), fmt_pct(max_dbt))
with m4: simple_metric(t("min_cash"), fmt_uzs(min_cf))
with m5: simple_metric(t("first_high_month"), str(fhm) if fhm else t("n_a"))

# Burden distribution
st.markdown(f"### {t('burden_distribution')}")
d1, d2, d3, d4 = st.columns(4)
cols_map = {"Low": d1, "Medium": d2, "High": d3, "Critical": d4}
for lvl, col in cols_map.items():
    cnt = int(burden_dist.loc[burden_dist["burden_level"]==lvl,"months_count"].values[0])
    with col:
        st.markdown(pressure_badge(lvl), unsafe_allow_html=True)
        lbl_key = {"Low":"low_months","Medium":"medium_months","High":"high_months","Critical":"critical_months"}[lvl]
        st.metric(t(lbl_key), cnt)

# ── CHART 1: Burden level over time ──
st.markdown(f"### {t('chart_burden_title')}")

BURDEN_COLORS = {"Low": "#10b981", "Medium": "#f59e0b", "High": "#f97316", "Critical": "#ef4444"}
BURDEN_NUM    = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}

fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=sim["date"], y=sim["payment_to_income_pct"],
    mode="lines", name=t("col_pti"),
    line=dict(color="#2563eb", width=2.5),
    hovertemplate="%{x|%b %Y}<br>PTI: %{y:.1f}%<extra></extra>",
))
fig1.add_trace(go.Scatter(
    x=sim["date"], y=sim["total_debt_burden_pct"],
    mode="lines", name=t("col_debt"),
    line=dict(color="#7c3aed", width=2, dash="dash"),
    hovertemplate="%{x|%b %Y}<br>TDB: %{y:.1f}%<extra></extra>",
))
for threshold, color, label in [(30,"#10b981","30%"), (40,"#f59e0b","40%"), (50,"#ef4444","50%")]:
    fig1.add_hline(y=threshold, line_dash="dot", line_color=color,
                   annotation_text=label, annotation_position="right")
fig1.update_layout(
    height=320, margin=dict(t=20,b=30,l=40,r=60),
    paper_bgcolor="white", plot_bgcolor="#f8fafc",
    legend=dict(orientation="h", y=-0.2),
    xaxis_title="", yaxis_title="%",
    hovermode="x unified",
)
st.plotly_chart(fig1, use_container_width=True)
st.caption(t("forecast_caption"))

# ── CHART 2: Free cash flow ──
st.markdown(f"### {t('chart_cash_title')}")

bar_colors = [BURDEN_COLORS.get(b,"#2563eb") for b in sim["predicted_user_repayment_burden"]]
fig2 = go.Figure()
fig2.add_trace(go.Bar(
    x=sim["date"], y=sim["monthly_cash_flow_after_payment"],
    marker_color=bar_colors,
    hovertemplate="%{x|%b %Y}<br>%{y:,.0f} UZS<extra></extra>",
    name=t("col_cash"),
))
fig2.add_hline(y=0, line_color="#ef4444", line_width=1.5)
fig2.update_layout(
    height=280, margin=dict(t=20,b=30,l=40,r=20),
    paper_bgcolor="white", plot_bgcolor="#f8fafc",
    xaxis_title="", yaxis_title="UZS",
    showlegend=False, hovermode="x unified",
)
st.plotly_chart(fig2, use_container_width=True)

# ── CHART 3: Macro context ──
with st.expander(f"📊 {t('economic_context_label')}"):
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=macro_forecast["date"], y=macro_forecast["inflation_yoy_pct"],
        mode="lines", name=t("col_inflation"), line=dict(color="#f97316",width=2)))
    fig3.add_trace(go.Scatter(x=macro_forecast["date"], y=macro_forecast["policy_rate_pct"],
        mode="lines", name=t("col_rate"), line=dict(color="#7c3aed",width=2)))
    fig3.add_trace(go.Scatter(x=macro_forecast["date"], y=macro_forecast["real_wage_growth_pct"],
        mode="lines", name=t("col_avg_salary"), line=dict(color="#10b981",width=2,dash="dash")))
    fig3.update_layout(height=280, margin=dict(t=20,b=30,l=40,r=20),
        paper_bgcolor="white", plot_bgcolor="#f8fafc",
        legend=dict(orientation="h",y=-0.25), xaxis_title="", yaxis_title="%",
        hovermode="x unified")
    st.plotly_chart(fig3, use_container_width=True)
    st.markdown(f"<div class='small-muted'>{t('economic_context_note')}</div>", unsafe_allow_html=True)

# ── Reasons ──
st.markdown(f"### {t('why_result')}")
top_rows = sim.sort_values(["user_pressure_score","loan_month"], ascending=[False,True]).head(10)
seen_keys: list[str] = []
for keys in top_rows["reason_keys"].tolist():
    for k in keys:
        if k not in seen_keys:
            seen_keys.append(k)
for k in seen_keys[:7]:
    st.write(f"- {t(k)}.")

# ── Personalised recommendations ──
st.markdown(f"### {t('improve_result')}")
recs = generate_recommendations(level, user, {**summary, "avg_pti_pct": avg_pti}, sim)
for r in recs:
    st.write(f"- {r}")

# ── Monthly table ──
st.markdown(f"### {t('monthly_table')}")
show_cols = ["date","loan_month","monthly_payment","projected_user_income","projected_essential_expenses",
             "payment_to_income_pct","total_debt_burden_pct","monthly_cash_flow_after_payment",
             "projected_balance_after_payment","expected_inflation_yoy_pct",
             "expected_refinancing_rate_pct","expected_average_salary","predicted_user_repayment_burden"]
tbl = sim[show_cols].copy()
tbl["predicted_user_repayment_burden"] = tbl["predicted_user_repayment_burden"].map(pressure_display)
tbl = tbl.rename(columns={
    "date": t("col_date"), "loan_month": t("col_month"), "monthly_payment": t("col_payment"),
    "projected_user_income": t("col_income"), "projected_essential_expenses": t("col_expenses"),
    "payment_to_income_pct": t("col_pti"), "total_debt_burden_pct": t("col_debt"),
    "monthly_cash_flow_after_payment": t("col_cash"),
    "projected_balance_after_payment": t("col_balance"),
    "expected_inflation_yoy_pct": t("col_inflation"),
    "expected_refinancing_rate_pct": t("col_rate"),
    "expected_average_salary": t("col_avg_salary"),
    "predicted_user_repayment_burden": t("col_burden"),
})
num_cols = [t("col_payment"),t("col_income"),t("col_expenses"),t("col_cash"),t("col_balance"),t("col_avg_salary")]
pct_cols = [t("col_pti"),t("col_debt"),t("col_inflation"),t("col_rate")]
fmt = {c:"{:,.0f}" for c in num_cols if c in tbl.columns}
fmt.update({c:"{:.1f}" for c in pct_cols if c in tbl.columns})
st.dataframe(tbl.style.format(fmt), use_container_width=True, hide_index=True)

csv = sim.to_csv(index=False).encode("utf-8")
st.download_button(t("download_csv"), data=csv, file_name="loan_burden_simulation.csv", mime="text/csv")

# ── Disclaimer ──
st.markdown(f"<div class='disclaimer'><b>{t('research_disclaimer')}</b></div>", unsafe_allow_html=True)
