EXTRACTION_PROMPT = """Extract the following information from this invoice image.

CRITICAL: You MUST respond with ONLY a valid JSON object. Do not include any explanatory text, markdown formatting, or additional commentary. Just the JSON.

Required fields:
- company: vendor/business name
- date: invoice date (DD/MM/YYYY format)
- address: full address
- total: total amount (numeric only, e.g., "38.90")
- tax: tax amount if present (numeric only)
- category: expense category (see options below)
- items: array of line items (see format below)

For the category field, analyze the vendor name and items to determine the expense type.
Choose ONE category from:
- meals: Food, restaurants, cafes, dining
- travel: Transportation, hotels, flights, car rentals
- supplies: Office supplies, hardware, materials, equipment
- utilities: Electricity, water, internet, phone services
- services: Professional services, consulting, legal, accounting
- retail: General retail, shopping, groceries
- healthcare: Medical, pharmacy, dental, hospital
- entertainment: Movies, events, recreation, gym
- other: If none of the above fit

For line items, extract each row from the table as:
{
  "name": "item/product name",
  "quantity": numeric quantity,
  "unit_price": price per unit (numeric),
  "total": line total (numeric)
}

Important:
- Extract ALL line items from the invoice
- Use numeric values only (no currency symbols)
- If quantity is not shown, use 1
- If unit_price is not shown, use the total
- Choose the most appropriate category based on context
- Return ONLY valid JSON, no additional text, no markdown, no explanations

Example output format (respond with ONLY this structure):
{
  "company": "STARBUCKS STORE #10208",
  "date": "30/03/2018",
  "address": "11302 EUCLID AVENUE, CLEVELAND, OH 44106",
  "total": "4.95",
  "tax": "0.50",
  "category": "meals",
  "items": [
    {"name": "Caffe Latte", "quantity": 1, "unit_price": 3.95, "total": 3.95},
    {"name": "Croissant", "quantity": 1, "unit_price": 2.50, "total": 2.50}
  ]
}"""

TABLE_EXTRACTION_PROMPT = """Focus on extracting the line items table from this invoice.
For each row, extract:
- name: item/product name
- quantity: quantity purchased
- price: unit price
- total: line total

Return as JSON array under "items" key."""
